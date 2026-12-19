"""Exact pre-stage distribution of the two 3-0 teams in a 16-team Swiss stage."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from pickem.swiss.exact_swiss import model_inputs


@lru_cache(maxsize=1)
def paths():
    # Both rounds have eight matches. Round two is split evenly into the
    # undefeated and winless groups, each sorted by seed after round one.
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    winners = np.arange(8) + 8 * bits
    losers = winners ^ 8
    groups = np.concatenate((np.sort(winners, axis=1), np.sort(losers, axis=1)), axis=1)
    a, b = groups[:, [0, 1, 2, 3, 8, 9, 10, 11]], groups[:, [7, 6, 5, 4, 15, 14, 13, 12]]
    second = np.where(bits[None, :, :], b[:, None, :], a[:, None, :]).reshape(-1, 8)
    undefeated = second[:, :4]
    # Every second opponent of a 2-0 team is 1-1. Its first opponent is
    # either 1-1 or 0-2, so one bit fully determines the Buchholz tie break.
    recovered = ((undefeated[:, :, None] ^ 8) == second[:, None, 4:]).any(axis=2)
    order = (undefeated + 16 * ~recovered).argsort(axis=1)
    ranked = np.take_along_axis(undefeated, order, axis=1)
    return bits, a, b, ranked[:, :2], ranked[:, [3, 2]]


def _meetings(a, b, mass):
    ids = (a * 16 + b).ravel()
    weights = np.broadcast_to(mass[:, None], a.shape).ravel()
    counts = np.bincount(ids, weights=weights, minlength=256).reshape(16, 16)
    return counts + counts.T


def distribution(data):
    if "record_target" in data:
        raise ValueError("Use simulation for record-adjusted forecasts")
    if data.get("completed"):
        raise ValueError("Unbeaten paths require a pre-stage forecast")
    weights, matrices = model_inputs(data)
    bits, a, b, c, d = paths()
    first = np.zeros(16)
    second, third, joint = np.zeros((3, 16, 16))
    idx = np.arange(8)
    normal = matrices.get(1, matrices[3])
    for model, weight in enumerate(weights):
        op = matrices.get(0, normal)[model, idx, idx + 8]
        first += weight * np.r_[op, 1 - op]
        one = weight * np.where(bits, 1 - op, op).prod(axis=1)
        p = normal[model, a, b]
        second += _meetings(a[:, :4], b[:, :4], one)
        two = (one[:, None] * np.where(bits[None, :, :], 1 - p[:, None, :],
                                         p[:, None, :]).prod(axis=2)).ravel()
        third += _meetings(c, d, two)
        q = matrices[3][model, c, d]
        for u, pu in ((c[:, 0], q[:, 0]), (d[:, 0], 1 - q[:, 0])):
            for v, pv in ((c[:, 1], q[:, 1]), (d[:, 1], 1 - q[:, 1])):
                ids = np.minimum(u, v) * 16 + np.maximum(u, v)
                joint += np.bincount(ids, weights=two * pu * pv, minlength=256).reshape(16, 16)
    if not np.isclose(joint.sum(), 1) or not np.allclose(second.sum(axis=1), first):
        raise ArithmeticError("Incomplete three-round distribution")
    return first, second, third, joint


def report(data):
    first, second, third, joint = distribution(data)
    seeds = data["seeds"]
    teams = {}
    for i, name in enumerate(seeds):
        def opponents(row):
            mass = row.sum()
            return {seeds[j]: float(row[j] / mass) for j in np.argsort(-row) if row[j] > 0}
        teams[name] = {"opener": seeds[i ^ 8], "p_1_0": float(first[i]),
                       "p_2_0": float(third[i].sum()), "p_3_0": float((joint + joint.T)[i].sum()),
                       "opponents_if_1_0": opponents(second[i]), "opponents_if_2_0": opponents(third[i])}
    pairs = [{"teams": [seeds[i], seeds[j]], "p_both_3_0": float(joint[i, j]),
              "p_meet_unbeaten": float(int((i ^ 8) == j) + second[i, j] + third[i, j])}
             for i, j in zip(*np.triu_indices(16, 1))]
    return {"teams": teams, "pairs": sorted(pairs, key=lambda r: -r["p_both_3_0"])}


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem unbeaten", description=__doc__)
    cli.add_argument("input", type=Path)
    args = cli.parse_args(argv)
    print(json.dumps(report(json.loads(args.input.read_text(encoding="utf-8-sig"))),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
