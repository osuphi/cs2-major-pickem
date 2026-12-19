"""Audit pre-stage Swiss cards with a common shortlist and fresh, paired validation.

Pass two or more forecast JSON files and optionally a JSON list of cards.
The FIRST card is the incumbent. Validation cannot choose the challenger.
"""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np

from pickem.evaluation.card_comparison import _passes
from pickem.evaluation.decision_audit import allocations
from pickem.swiss.exact_swiss import model_inputs, sample_outcomes
from pickem.optimization.local_search import bitplanes
from pickem.optimization.optimize import joint_search, local_candidates, neighbors, pass_count, rank_cards, reassign

SLOTS = ("3-0", "advances", "0-3")


def _validate(data):
    if len(data) < 2:
        raise ValueError("Supply at least two pre-stage forecasts")
    base = data[0]
    day = date.fromisoformat(base.get("date") or "")
    for d in data:
        if (d.get("completed") or "record_target" in d or d.get("seeds") != base["seeds"]
                or d.get("date") != base["date"]
                or d.get("all_bo3", False) != base.get("all_bo3", False)
                or ("training_cutoff" in d and date.fromisoformat(d["training_cutoff"]) > day)):
            raise ValueError("Require matching pre-stage dates, seeds, formats and valid cutoffs")
        model_inputs(d)


def _ticket(seeds, card):
    if (not isinstance(card, dict) or set(card) != set(SLOTS)
            or any(not isinstance(v, list) or not all(isinstance(t, str) for t in v)
                   for v in card.values())):
        raise ValueError("Expected one card with a team list for each slot")
    allocations(seeds, card)
    return tuple(sum(1 << seeds.index(t) for t in card[s]) for s in SLOTS)


def _card(seeds, ticket):
    return {s: [t for i, t in enumerate(seeds) if m & (1 << i)]
            for s, m in zip(SLOTS, ticket)}


def _extend(pool, leaders):
    for t in set(leaders):
        pool.add(t)
        pool.update(neighbors(t))
        pool.update(reassign([t]))


def _score(tickets, planes):
    return np.array([[pass_count(t, p) for p in planes] for t in tickets], dtype=np.int64)


def _pool(data, anchors, n, streams):
    # Discover once. All blocks rank exactly the same alternatives.
    pool = set(anchors)
    planes = []
    for model, stream in zip(data, streams):
        plane = bitplanes(sample_outcomes(model, n, stream))
        planes.append(plane)
        strong = local_candidates(plane, stream)
        pool.update(strong)
        _extend(pool, [min(strong, key=lambda t: (-pass_count(t, plane), t))])
    initial = sorted(pool)
    counts = _score(initial, planes)
    orders, _ = rank_cards(initial, counts)
    leaders = [initial[orders["regret"][0]]]
    leaders += [initial[i] for i in counts.argmax(axis=0)]
    _extend(pool, leaders + list(anchors))
    return initial, initial + sorted(pool.difference(initial))


def _paired(counts, n, margin):
    """Columns per model: incumbent passes, challenger passes, rescues, losses."""
    before, after, gained, lost = counts.T
    if not np.array_equal(after - before, gained - lost):
        raise AssertionError("Inconsistent paired comparisons")
    delta = (gained - lost) / n
    variances = np.maximum((gained + lost) / n - delta**2, 0) / (n - 1)
    se = float(np.sqrt(variances.sum()) / len(delta))
    d = float(delta.mean())
    lower = d - 1.96 * se
    return dict(before=float(before.mean() / n), after=float(after.mean() / n),
                gained=int(gained.sum()), lost=int(lost.sum()), delta=d,
                by_model=delta.tolist(), standard_error=se, lower=lower,
                switch=bool(lower > margin and min(delta) >= 0))


def _validate_pairs(data, anchors, winner, n, streams, margin):
    """No adaptive stopping. Use the same paths for every fixed pair in a model."""
    layouts = {t: allocations(data[0]["seeds"], _card(data[0]["seeds"], t))[0]
               for t in set(anchors) | {winner}}
    counts = np.zeros((len(anchors), len(data), 4), dtype=np.int64)
    for j, (model, stream) in enumerate(zip(data, streams)):
        size = 50000
        for start, chunk in zip(range(0, n, size), stream.spawn((n + size - 1) // size)):
            roles = sample_outcomes(model, min(n - start, size), chunk)
            passed = {t: _passes(roles, layout) for t, layout in layouts.items()}
            b = passed[winner]
            for i, t in enumerate(anchors):
                a = passed[t]
                counts[i, j] += [a.sum(), b.sum(), (b & ~a).sum(), (a & ~b).sum()]
    return [_paired(row, n, margin) for row in counts]


def audit(forecasts, cards=None, *, seed=932581, discovery=60000, per_block=250000,
          blocks=4, validation=500000, margin=.005):
    """Return one consensus choice and one guarded decision, plus diagnostics.

    Supply a fresh random seed unrelated to the input cards. No real results
    are needed. The Monte Carlo error covers fixed forecasts and cards only.
    """
    _validate(forecasts)
    if (any(type(v) is not int for v in (seed, discovery, per_block, blocks, validation))
            or seed < 0 or min(discovery, per_block) < 100 or blocks < 2 or validation < 2
            or not 0 <= margin < 1):
        raise ValueError("Invalid seed, simulation budget, block count or margin")
    generated = cards is None
    if generated:
        if seed in (42, 808, 2026):
            raise ValueError("Use an audit seed distinct from the automatic card search seeds")
        cards = [joint_search(forecasts, n, s, 1)["finalists"][0]["card"]
                 for s, n in ((42, 100000), (808, 20000), (2026, 20000))]
    if not isinstance(cards, list) or not cards:
        raise ValueError("Supply a non-empty JSON list of cards")
    seeds = forecasts[0]["seeds"]
    anchors = [_ticket(seeds, c) for c in cards]
    search, selection, test = np.random.SeedSequence(seed).spawn(3)
    initial, pool = _pool(forecasts, anchors, discovery, search.spawn(len(forecasts)))
    total = np.zeros((len(pool), len(forecasts)), dtype=np.int64)
    winners = []
    for split in selection.spawn(blocks):
        planes = [bitplanes(sample_outcomes(d, per_block, s))
                  for d, s in zip(forecasts, split.spawn(len(forecasts)))]
        counts = _score(pool, planes)
        order, _ = rank_cards(pool, counts)
        winners.append(pool[order["regret"][0]])
        total += counts
    order, regret = rank_cards(pool, total)
    best, second = order["regret"][:2]
    # Common reference optima isolate the effect of the enlarged candidate set.
    restricted = next(i for i in order["regret"] if i < len(initial))
    winner = pool[best]
    locked = list(dict.fromkeys(anchors + [pool[restricted], pool[second]] + winners))
    checks = _validate_pairs(forecasts, locked, winner, validation,
                             test.spawn(len(forecasts)), margin)
    comparisons = dict(zip(locked, checks))
    selected = winner if comparisons[anchors[0]]["switch"] else anchors[0]
    n = per_block * blocks

    def detail(t):
        i = pool.index(t)
        return dict(card=_card(seeds, t), selection_max_regret=float(regret[i] / n),
                    selection_by_model=(total[i] / n).tolist(),
                    paired_vs_winner=comparisons[t])

    return dict(method="common_pool_regret", seed=seed, automatic_anchors=generated,
                models=len(forecasts), date=forecasts[0]["date"], discovery=discovery,
                blocks=blocks, per_block=per_block, validation_per_model=validation,
                margin=margin, original_size=len(initial), expanded_size=len(pool),
                anchors=[detail(t) for t in anchors], distinct_anchors=len(set(anchors)),
                block_winners=[_card(seeds, t) for t in winners],
                distinct_block_winners=len(set(winners)), block_agreement=winners.count(winner),
                restricted=detail(pool[restricted]), runner_up=detail(pool[second]),
                winner=_card(seeds, winner), selected=_card(seeds, selected),
                winner_in_initial=winner in initial,
                selection_by_model=(total[best] / n).tolist(),
                selection_max_regret=float(regret[best] / n),
                regret_gap=float((regret[second] - regret[best]) / n),
                switch=selected != anchors[0])


def main(argv=None):
    p = argparse.ArgumentParser(prog="pickem card-stability", description=__doc__)
    p.add_argument("forecasts", nargs="+", type=Path)
    p.add_argument("--cards", type=Path, help="JSON list, incumbent FIRST. Omit for legacy runs.")
    p.add_argument("--output", type=Path, help="New JSON file, defaults to standard output")
    p.add_argument("--seed", type=int, default=932581)
    p.add_argument("--discovery", type=int, default=60000)
    p.add_argument("--per-block", type=int, default=250000)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--validation", type=int, default=500000)

    def load(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    args = p.parse_args(argv)
    try:
        if args.output is not None and args.output.exists():
            p.error("Choose a new path for --output")
        result = audit([load(path) for path in args.forecasts],
                       load(args.cards) if args.cards is not None else None,
                       seed=args.seed, discovery=args.discovery, per_block=args.per_block,
                       blocks=args.blocks, validation=args.validation)
        report = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output is None:
            print(report)
        else:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(report + "\n")
    except (ValueError, TypeError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
