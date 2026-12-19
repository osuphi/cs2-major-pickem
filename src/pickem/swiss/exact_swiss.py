"""Exact five-hit Pick'Em probabilities after two complete Swiss rounds.

Run pickem exact-swiss INPUT.json. Supply seeds (16 names in seed order),
all_bo3 (boolean, default false), completed (rounds of [winner, loser]), cards
(name -> {"3-0": [...], "advances": [...], "0-3": [...]}), and models.
Each model has a positive weight and a bo3 matrix in seed order. Mixed-format
events also require bo1. Entry [i][j] is the probability of i beating j.
Use pre-stage matrices: observed matches update the relative model weights.
The last supplied round may be partial. All inputs and output are caller-owned.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from pickem.swiss.swiss_rules import round_pairings
from pickem.swiss.swiss_sampling import PICKS, RECORDS, simulate, tilt


def model_inputs(data, *, expand=True):
    teams = data["seeds"]
    if len(teams) != 16 or not all(isinstance(t, str) and t for t in teams) or len(set(teams)) != 16:
        raise ValueError("Supply 16 distinct team names in official seed order")
    all_bo3 = data.get("all_bo3", False)
    if type(all_bo3) is not bool:
        raise ValueError("all_bo3 must be a boolean")

    models = data["models"]
    prior = np.array([m["weight"] for m in models], dtype=float)
    if not len(models) or not np.all(np.isfinite(prior) & (prior > 0)):
        raise ValueError("Supply at least one model with a finite positive weight")
    probabilities = {}
    off_diag = ~np.eye(16, dtype=bool)
    for fmt in ((3,) if all_bo3 else (1, 3)):
        matrices = np.array([m[f"bo{fmt}"] for m in models], dtype=float)
        if matrices.shape != (len(models), 16, 16):
            raise ValueError(f"Expected a 16 by 16 BO{fmt} matrix for each model")
        values = matrices[:, off_diag]
        if not np.all((values >= 0) & (values <= 1)) or not np.allclose(
            values + matrices.transpose(0, 2, 1)[:, off_diag], 1, rtol=0, atol=1e-10
        ):
            raise ValueError(f"BO{fmt} probabilities must be complementary and in [0, 1]")
        probabilities[fmt] = matrices

    if "opening" in data:
        shifts = np.array(data["opening"], dtype=float)
        if shifts.shape != (8,) or not np.all(np.isfinite(shifts)):
            raise ValueError("Supply eight finite opening log-odds adjustments")
        first = probabilities[3 if all_bo3 else 1].copy()
        i = np.flatnonzero(shifts)
        p = first[:, i, i + 8]
        num = p * np.exp(np.clip(shifts[i], -30, 30))
        win = num / ((1 - p) + num)
        first[:, i, i + 8] = win
        first[:, i + 8, i] = 1 - win
        probabilities[0] = first
    if expand and "form" in data:
        from pickem.swiss.swiss_forecast import expand_form
        form = dict(data["form"])
        prior, probabilities = expand_form(prior, probabilities, **form, opening_bo=3 if all_bo3 else 1)
    return prior / prior.sum(), probabilities


def _forecast(data, draws, seed, samples_only):
    weights, probabilities = model_inputs(data)
    teams = data["seeds"]
    models = data["models"]
    ids = range(len(teams))
    index = {name: i for i, name in enumerate(teams)}
    seed_index = dict(enumerate(ids))
    all_bo3 = data.get("all_bo3", False)

    cards = {}
    for name, card in data.get("cards", {}).items():
        slots = [card[key] for key in ("3-0", "advances", "0-3")]
        picks = [index[t] for group in slots for t in group]
        if list(map(len, slots)) != [2, 6, 2] or len(set(picks)) != 10:
            raise ValueError(f"Invalid 2/6/2 picks for {name}")
        cards[name] = picks
    if not cards and not samples_only:
        raise ValueError("Supply at least one card")

    known = data.get("completed", [])
    if known and "record_target" in data:
        raise ValueError("Record adjustment is pre-stage only. Use the original forecast for live scoring.")
    if "record_target" in data and tuple(data.get("record_columns", RECORDS)) != RECORDS:
        raise ValueError("Unexpected Swiss record column order")
    sizes = (8, 8, 8, 6, 3)
    if len(known) > 5:
        raise ValueError("A Swiss stage has five rounds")
    if draws is None and (len(known) < 2 or any(len(known[k]) != 8 for k in range(2))):
        raise ValueError("Complete the first two rounds before exact enumeration")
    records = [(0, 0)] * 16
    history = [set() for _ in ids]
    fixed = {}
    start = 0

    def pairings(k, rec, hist):
        pairs = round_pairings(ids, k, rec, hist, seed_index, all_bo3)
        if k == 0 and 0 in probabilities:
            return [(i, j, 0) for i, j, _ in pairs]
        return pairs

    def advance(rec, hist, pairs, winners):
        rec = rec.copy()
        hist = [s.copy() for s in hist]
        for (i, j, _), winner in zip(pairs, winners):
            loser = j if winner == i else i
            rec[winner] = (rec[winner][0] + 1, rec[winner][1])
            rec[loser] = (rec[loser][0], rec[loser][1] + 1)
            hist[i].add(j)
            hist[j].add(i)
        return rec, hist

    for k, results in enumerate(known):
        pairs = pairings(k, records, history)
        valid = {frozenset((i, j)): fmt for i, j, fmt in pairs}
        fixed = {}
        for row in results:
            winner, loser = map(index.__getitem__, row[:2])
            key = frozenset((winner, loser))
            if key not in valid or key in fixed:
                raise ValueError(f"Result conflicts with round {k + 1} pairings")
            fixed[key] = winner
            weights *= probabilities[valid[key]][:, winner, loser]
            if weights.sum() == 0:
                raise ValueError("Observed results have zero probability under all models")
            weights /= weights.sum()
        if len(results) < sizes[k]:
            if k + 1 != len(known):
                raise ValueError("Complete each round before supplying the next")
            break
        records, history = advance(records, history, pairs, [fixed[frozenset((i, j))] for i, j, _ in pairs])
        fixed = {}
        start += 1

    # Enumerate final-round outcomes in batches. Every last-round winner goes 3-2.
    outcomes, masses = [], []
    def walk(k, rec, hist, mass):
        if k == 5:
            outcomes.append([[1 if s == (3, 0) else 2 if s[0] == 3 else 3 if s == (0, 3) else 0 for s in rec]])
            masses.append([mass.sum()])
            return
        pairs = pairings(k, rec, hist)
        choices = []
        for i, j, fmt in pairs:
            locked = fixed.get(frozenset((i, j))) if k == start else None
            choices.append([(locked, 1.)] if locked is not None else
                           [(i, probabilities[fmt][:, i, j]), (j, probabilities[fmt][:, j, i])])
        if k == 4:
            roles = [1 if s == (3, 0) else 2 if s[0] == 3 else 3 if s == (0, 3) else 0 for s in rec]
            block, totals = [], []
            for branch in product(*choices):
                final = roles.copy()
                prob = mass
                for winner, chance in branch:
                    final[winner] = 2
                    prob = prob * chance
                block.append(final)
                totals.append(prob.sum())
            outcomes.append(block)
            masses.append(totals)
            return
        for branch in product(*choices):
            winners, chances = zip(*branch)
            prob = mass
            for chance in chances:
                prob = prob * chance
            next_rec, next_hist = advance(rec, hist, pairs, winners)
            walk(k + 1, next_rec, next_hist, prob)

    if draws is None:
        walk(start, records, history, weights)
        roles = np.concatenate(outcomes).astype(np.int8)
        mass = np.concatenate(masses)
    else:
        if draws < 1:
            raise ValueError("draws must be positive")
        rng = np.random.default_rng(seed)
        selected = rng.choice(len(weights), draws, p=weights)
        if not known and "record_target" in data:
            results = simulate(selected, probabilities, rng, records=True)
            roles = PICKS[tilt(results, data["record_target"])]
        elif not known:
            roles = simulate(selected, probabilities, rng)
        else:
            roles = np.empty((draws, 16), dtype=np.int8)
        for sample, model in enumerate(selected if known else ()):
            rec, hist = records, history
            for k in range(start, 5):
                pairs = pairings(k, rec, hist)
                winners = []
                for i, j, fmt in pairs:
                    locked = fixed.get(frozenset((i, j))) if k == start else None
                    if locked is None:
                        locked = i if rng.random() < probabilities[fmt][model, i, j] else j
                    winners.append(locked)
                rec, hist = advance(rec, hist, pairs, winners)
            roles[sample] = [1 if s == (3, 0) else 2 if s[0] == 3 else
                             3 if s == (0, 3) else 0 for s in rec]
        if samples_only:
            return roles
        mass = np.full(draws, 1.0 / draws)
    if not np.isclose(mass.sum(), 1):
        raise ArithmeticError("Incomplete probability distribution")
    rankings = {}
    for name, picks in cards.items():
        hits = (roles[:, picks] == [1, 1, 2, 2, 2, 2, 2, 2, 3, 3]).sum(axis=1)
        distribution = np.bincount(hits, weights=mass, minlength=11)
        rankings[name] = {"pass_probability": float(distribution[5:].sum()), "hit_distribution": distribution.tolist()}
    posterior = weights.reshape(len(models), -1).sum(axis=1)
    return {"outcome_count": len(mass), "posterior_weights": posterior.tolist(),
            "cards": dict(sorted(rankings.items(), key=lambda pair: -pair[1]["pass_probability"]))}


def evaluate(data, draws=None, seed=42):
    return _forecast(data, draws, seed, False)


def sample_outcomes(data, draws, seed):
    return _forecast(data, draws, seed, True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pickem exact-swiss", description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--draws", type=int, help="Monte Carlo sample count; omit for exact enumeration")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(json.loads(args.input.read_text(encoding="utf-8-sig")), args.draws, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
