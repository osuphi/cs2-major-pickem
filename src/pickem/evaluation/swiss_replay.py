"""Score the first pre-stage recommendation against a complete Swiss stage."""

import argparse
import json
from pathlib import Path

from pickem.swiss.exact_swiss import sample_outcomes
from pickem.optimization.optimize import search


def score(data, card, rounds):
    if list(map(len, rounds)) != [8, 8, 8, 6, 3]:
        raise ValueError("Supply all five rounds of a complete Swiss stage")
    # Reuse the simulator's verification of every pairing and the 2/6/2 layout.
    # No matches are drawn when all 33 results are locked.
    locked = dict(data, cards={"selected": card}, completed=rounds)
    locked.pop("record_target", None)  # Every result is fixed, so no forecast adjustment applies.
    roles = sample_outcomes(locked, 1, 0)[0]
    slots = ("3-0", "advances", "0-3")
    actual = {slot: sorted(t for t, r in zip(data["seeds"], roles) if r == i)
              for i, slot in enumerate(slots, 1)}
    hits = {slot: sorted(set(actual[slot]) & set(card[slot])) for slot in slots}
    count = sum(map(len, hits.values()))
    return dict(actual=actual, hits=hits, count=count, passed=count >= 5)


def replay(data, rounds, draws, seed, recheck=False, role_models=(), precise_roles=False,
           joint_models=(), criterion="regret"):
    selected = search(data, None, draws, seed, 1, recheck=recheck, role_models=role_models,
                      precise_roles=precise_roles, joint_models=joint_models, criterion=criterion)["finalists"][0]
    if joint_models:
        selected["criterion"] = criterion
    return dict(seed=seed, draws=draws, **selected, **score(data, selected["card"], rounds))


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem swiss-replay", description=__doc__)
    cli.add_argument("forecast", type=Path)
    cli.add_argument("results", type=Path, help="JSON array of rounds containing [winner, loser] pairs")
    cli.add_argument("--draws", type=int, default=20000)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--recheck", action="store_true")
    cli.add_argument("--precise-roles", action="store_true")
    cli.add_argument("--role-model", type=Path, action="append", default=[])
    cli.add_argument("--joint-model", type=Path, action="append", default=[])
    cli.add_argument("--criterion", choices=("regret", "mean", "floor"), default="regret")
    args = cli.parse_args(argv)
    forecast = json.loads(args.forecast.read_text(encoding="utf-8-sig"))
    results = json.loads(args.results.read_text(encoding="utf-8-sig"))
    alternatives = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.role_model]
    joint = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.joint_model]
    print(json.dumps(replay(forecast, results, args.draws, args.seed, args.recheck, alternatives,
                            args.precise_roles, joint, args.criterion),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
