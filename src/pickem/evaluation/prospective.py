"""Save the first joint Pick'Em recommendation before lock and score it unchanged."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from pickem.swiss.exact_swiss import model_inputs
from pickem.optimization.optimize import joint_search
from pickem.evaluation.swiss_replay import score


def _hash(value):
    return sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc)


def _card(order):
    return {"3-0": order[:2], "advances": order[2:8], "0-3": order[-2:]}


def freeze(path, inputs, deadline, draws=100000, seed=42):
    if deadline.tzinfo is None or _now() >= deadline:
        raise ValueError("Provide a future lock time with time zone")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if len(inputs) < 2:
        raise ValueError("At least two forecasts required")
    first = inputs[0]
    if deadline.astimezone(timezone.utc).date().isoformat() > first["date"]:
        raise ValueError("Lock cannot fall after the stage date")
    strength = np.zeros(16)
    for forecast in inputs:
        if forecast.get("completed") or forecast.get("training_cutoff", first["date"]) > first["date"]:
            raise ValueError("Forecast must predate the stage")
        if "market_lock" in forecast and datetime.fromisoformat(forecast["market_lock"]) > deadline:
            raise ValueError("Market data extends past the lock")
        weights, prob = model_inputs(forecast)
        matrices = prob[3].copy()
        matrices[:, np.arange(16), np.arange(16)] = 0
        strength += weights @ matrices.sum(axis=2)
    selected = joint_search(inputs, draws, seed, 1, criterion="regret")["finalists"][0]
    rank = [first["seeds"][int(i)] for i in np.argsort(-strength, kind="stable")]
    now = _now()
    if now >= deadline:
        raise ValueError("Lock passed before selection finished")
    record = dict(version=1, created=now.isoformat(), deadline=deadline.isoformat(),
                  models=inputs, seed=seed, draws=draws, method="regret",
                  estimate=selected["held_out_mean"],
                  cards={"joint": selected["card"], "strength": _card(rank),
                         "seeds": _card(first["seeds"])})
    digest = _hash(record)
    text = json.dumps(dict(record=record, sha256=digest), indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return digest


def review(path, rounds, expected_hash=None):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    d = bundle["record"]
    if (_hash(d) != bundle["sha256"] or d["version"] != 1
            or (expected_hash is not None and expected_hash != bundle["sha256"])):
        raise ValueError("Forecast fingerprint mismatch")
    if datetime.fromisoformat(d["created"]) >= datetime.fromisoformat(d["deadline"]):
        raise ValueError("Forecast not frozen in time")
    return {name: score(d["models"][0], card, rounds) for name, card in d["cards"].items()}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pickem prospective", description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    save = modes.add_parser("freeze")
    save.add_argument("archive", type=Path)
    save.add_argument("models", nargs="+", type=Path)
    save.add_argument("--lock", required=True, type=datetime.fromisoformat)
    check = modes.add_parser("score")
    check.add_argument("archive", type=Path)
    check.add_argument("rounds", type=Path)
    check.add_argument("--sha256")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        print(freeze(args.archive, [json.loads(p.read_text(encoding="utf-8-sig"))
                                    for p in args.models], args.lock))
    else:
        games = json.loads(args.rounds.read_text(encoding="utf-8-sig"))
        print(json.dumps(review(args.archive, games, args.sha256), indent=2))


if __name__ == "__main__":
    main()
