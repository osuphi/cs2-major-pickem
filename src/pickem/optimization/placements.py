"""Optimize only the two unbeaten placements for a preselected 2/6/2 ticket."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from pickem.swiss.exact_swiss import sample_outcomes
from pickem.swiss.unbeaten import distribution


def pair_cells(draws):
    rows, seeds = np.nonzero(draws == 1)
    if not np.array_equal(rows, np.repeat(np.arange(len(draws)), 2)):
        raise ValueError("Every simulated stage must have exactly two 3-0 teams")
    return 16 * seeds[::2] + seeds[1::2]


def _correction(training, target, counts, held_counts):
    # Predict conditional pass rates from the OTHER fold. Ten pseudo-draws
    # shrink rare pairs toward the fold mean. This avoids zero-cell division.
    overall = training.sum() / counts.sum()
    conditional = (training + 10 * overall) / (counts + 10)
    return (target * held_counts.sum() - held_counts) @ conditional


def compare(data, card, draws=20000, seed=42):
    if draws < 100:
        raise ValueError("Use at least 100 draws per split")
    seeds = data["seeds"]
    _, _, _, joint = distribution(data)
    checked = dict(data, cards={"fixed": card})
    # Keep these streams separate from optimize.search's three splits.
    streams = np.random.SeedSequence(seed).spawn(5)
    selection = sample_outcomes(checked, draws, streams[3])
    test = sample_outcomes(checked, draws, streams[4])
    field = sorted(seeds.index(t) for t in card["3-0"] + card["advances"])
    out = [seeds.index(t) for t in card["0-3"]]
    target = joint.ravel()
    cells = pair_cells(selection)
    counts = [np.bincount(cells[i::2], minlength=256) for i in range(2)]
    choices = []

    def initial(roles):
        return (roles[:, field] == 2).sum(axis=1) + (roles[:, out] == 3).sum(axis=1)

    def passed(roles, hits, a, b):
        return hits + (roles[:, a] == 1) + (roles[:, b] == 1) - (roles[:, a] == 2) - (roles[:, b] == 2) >= 5

    base, test_base = initial(selection), initial(test)
    for a, b in combinations(field, 2):
        success = passed(selection, base, a, b)
        correction = 0.
        for i in range(2):
            training = np.bincount(cells[i::2], weights=success[i::2], minlength=256)
            correction += _correction(training, target, counts[i], counts[1 - i])
        rank_score = (success.sum() + correction) / draws
        pick = {"3-0": [seeds[a], seeds[b]],
                "advances": [seeds[t] for t in field if t not in (a, b)], "0-3": list(card["0-3"])}
        choices.append({"card": pick, "original": set(pick["3-0"]) == set(card["3-0"]),
                        "p_both_3_0": float(joint[a, b]), "raw_rate": float(success.mean()),
                        "selection_score": float(rank_score),
                        "held_out_pass_rate": float(passed(test, test_base, a, b).mean())})
    choices.sort(key=lambda c: (-c["selection_score"], not c["original"]))
    return choices


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem placements", description=__doc__)
    cli.add_argument("forecast", type=Path)
    cli.add_argument("card", type=Path, help="Single card JSON or pickem optimize result (first finalist)")
    cli.add_argument("--draws", type=int, default=20000)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args(argv)
    forecast = json.loads(args.forecast.read_text(encoding="utf-8-sig"))
    ticket = json.loads(args.card.read_text(encoding="utf-8-sig"))
    if "finalists" in ticket:
        ticket = ticket["finalists"][0]["card"]
    print(json.dumps(compare(forecast, ticket, args.draws, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
