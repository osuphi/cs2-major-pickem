"""Audit a locked-in candidate before play, without changing the default optimizer."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from pickem.swiss.exact_swiss import model_inputs
from pickem.swiss.swiss_sampling import _batch


def count_distribution(probabilities):
    """Poisson-binomial distribution, assuming independence between stages."""
    pmf = np.ones(1)
    for p in probabilities:
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        pmf = np.convolve(pmf, (1-p, p))
    return pmf


def allocations(seeds, card):
    groups = [card[k] for k in ("3-0", "advances", "0-3")]
    names = [name for group in groups for name in group]
    if (list(map(len, groups)) != [2, 6, 2] or len(set(names)) != 10
            or not set(names).issubset(seeds)):
        raise ValueError("Invalid 2/6/2 allocation")
    ids = [seeds.index(n) for n in names]
    layouts = np.zeros((28, 16), dtype=np.int8)
    layouts[:, ids[:8]] = 2
    layouts[:, ids[8:]] = 3
    for i, pair in enumerate(combinations(ids[:8], 2)):
        layouts[i, list(pair)] = 1
    return layouts


def _draw(data, layouts, draws, stream):
    weights, probabilities = model_inputs(data)
    rng = np.random.default_rng(stream)
    selected = rng.choice(len(weights), draws, p=weights)
    opening = np.empty((draws, 8), bool)
    rates = np.zeros((17, len(layouts)))
    mass = np.zeros(17)
    scores = np.zeros(11)
    exposure = np.zeros((5, 256))
    impact = np.zeros_like(exposure)
    centered = np.zeros_like(exposure)
    slot_hits = np.zeros(3)
    for start in range(0, draws, 4096):
        batch = selected[start:start+4096]
        n = len(batch)
        trace = []

        def observe(k, a, b, won, p):
            if k == 0:
                opening[start:start+n] = won
            # Score derivative for a local log-odds shift favouring lower index.
            code = np.minimum(a, b)*16 + np.maximum(a, b)
            trace.append((code, np.where(a < b, won-p, p-won)))

        roles = _batch(batch, probabilities, rng.random((n, 33)), observe=observe)
        first = opening[start:start+n]
        p = probabilities.get(0, probabilities.get(1, probabilities[3]))
        odds = p[batch[:, None], np.arange(8), np.arange(8)+8]
        # A single scheduled match changes. Importance ratio works for p=0/1 too.
        factors = [np.ones((n, 1))]
        for shift in (.4, -.4):
            m = np.expm1(shift)
            factors.append((1+first*m)/(1+odds*m))
        hit = ((roles == layouts[0]) & (layouts[0] > 0))
        total = hit.sum(axis=1)
        scores += np.bincount(total, minlength=11)
        slot_hits += [hit[:, layouts[0] == i].sum() for i in (1, 2, 3)]
        # Start with all eight in ordinary advance, then substitute each pair.
        field = np.flatnonzero((layouts[0] == 1) | (layouts[0] == 2))
        ordinary = (roles[:, field] == 2).sum(axis=1) + (roles[:, layouts[0] == 3] == 3).sum(axis=1)
        diff = (roles == 1).astype(np.int8) - (roles == 2)
        passed = (ordinary[:, None] + diff @ (layouts == 1).T.astype(np.int8)) >= 5
        if not np.array_equal(passed[:, 0], total >= 5):
            raise RuntimeError("Inconsistent card scoring")
        weights_by_path = np.column_stack(factors)
        rates += weights_by_path.T @ passed
        mass += weights_by_path.sum(axis=0)
        for k, (code, grad) in enumerate(trace):
            exposure[k] += np.bincount(code.ravel(), minlength=256)
            impact[k] += np.bincount(code.ravel(), weights=(grad*passed[:, :1]).ravel(), minlength=256)
            centered[k] += np.bincount(code.ravel(), weights=grad.ravel(), minlength=256)
    return (rates/mass[:, None], scores/draws, slot_hits/draws, exposure/draws,
            (impact-centered*(scores[5:].sum()/draws))/draws, opening.mean(axis=0))


def audit(forecasts, card, draws=20000, seed=42):
    """Estimate sensitivity under an equal mixture, using independent selection and evaluation."""
    if not forecasts or draws < 100:
        raise ValueError("Provide pre-stage forecasts and at least 100 draws per model")
    seeds = forecasts[0]["seeds"]
    layouts = allocations(seeds, card)
    for d in forecasts:
        if (d.get("completed") or "record_target" in d or seeds != d["seeds"]
                or d.get("date") != forecasts[0].get("date")
                or d.get("all_bo3", False) != forecasts[0].get("all_bo3", False)):
            raise ValueError("Require aligned pre-stage forecasts without record resampling")
    streams = np.random.SeedSequence(seed).spawn(2*len(forecasts))
    results = []
    for split in range(2):
        group = [_draw(d, layouts, draws, streams[2*i+split]) for i, d in enumerate(forecasts)]
        results.append([np.mean(parts, axis=0) for parts in zip(*group)])
    selection = results[0][0]
    rates, pmf, slots, exposure, gradient, first = results[1]
    best = selection.argmax(axis=1)

    def pair(i):
        return [seeds[j] for j in np.flatnonzero(layouts[i] == 1)]

    def scenario(j):
        return dict(pass_fixed=rates[j, 0], picked=pair(best[j]),
                    # How much does reacting to a shock improve on no reaction?
                    gain_switch=rates[j, best[j]]-rates[j, best[0]])

    openings = [dict(teams=[seeds[i], seeds[i+8]], p_first=first[i],
                     plus=scenario(1+i), minus=scenario(9+i)) for i in range(8)]
    matches = [dict(round=int(k+1), teams=[seeds[c//16], seeds[c%16]],
                    reach=exposure[k, c], derivative=gradient[k, c])
               for k, c in zip(*np.nonzero(exposure))]
    matches.sort(key=lambda row: -abs(row["derivative"]))
    return dict(draws_per_split=draws*len(forecasts), seed=seed, pass_rate=pmf[5:].sum(),
                hits=pmf.tolist(), mean_slot_hits=slots.tolist(), baseline_pair=pair(best[0]),
                openings=openings, matches=matches)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pickem decision-audit", description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("forecasts", nargs="+", type=Path)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    inputs = [json.loads(f.read_text(encoding="utf-8-sig")) for f in args.forecasts]
    picks = json.loads(args.card.read_text(encoding="utf-8-sig"))
    print(json.dumps(audit(inputs, picks, args.draws, args.seed), indent=2))


if __name__ == "__main__":
    main()
