"""Experimental pre-lock signals for the Swiss simulator. No network access."""

from datetime import date, datetime, time, timedelta, timezone
from math import isfinite

import numpy as np
from scipy.special import expit, logit

from pickem.evaluation.decision_audit import allocations
from pickem_experiments.evidence import timestamp
from pickem.swiss.exact_swiss import model_inputs


def bucket_quote(points, *, stage, first, second, best_of, source, opened, starts_at, lock):
    """Convert a binary first-team price to a fair-odds row for opening_market.

    Point timestamps are Unix seconds. Require the entire observation bucket
    to precede lock. Zero-width observations can contain settlement payouts.
    """
    freeze = timestamp(lock)
    start = timestamp(starts_at)
    day = date.fromisoformat(stage)
    if (freeze > datetime.combine(day, time.min, timezone.utc) or start.date() != day
            or start <= freeze or best_of not in (1, 3) or not source.strip()
            or first.strip().casefold() == second.strip().casefold()):
        raise ValueError("Invalid opening market, stage or cutoff")
    earliest = timestamp(opened).timestamp()
    valid = {}
    for row in points:
        t, width = row["timestamp"], row["resolution_seconds"]
        if type(t) is not int or type(width) is not int or width < 0:
            raise ValueError("Invalid observation interval")
        if width == 0 or t < earliest or t + width >= freeze.timestamp():
            continue
        price = float(row["price"])
        if not isfinite(price) or not 0 < price < 1:
            continue
        if t in valid and valid[t] != (price, width):
            raise ValueError("Conflicting price samples")
        valid[t] = price, width
    if not valid:
        return None
    t = max(valid)
    p, width = valid[t]
    return dict(stage=stage, first=first, second=second, best_of=best_of, source=source,
                market="match_moneyline", phase="prematch", starts_at=starts_at,
                captured_at=datetime.fromtimestamp(t + width, timezone.utc).isoformat(),
                bucket_start=t, bucket_seconds=width, decimal_first=1/p, decimal_second=1/(1-p))


def opinion_forecast(data, ballots, lock, *, share=.20):
    """Conservative pairwise vote blend. Requires one dated ballot per contributor.

    Exact publication times use offsets. A UTC date alone is accepted only when
    the full publication day has elapsed before the stage day in UTC.
    """
    freeze = timestamp(lock)
    stage = date.fromisoformat(data["date"])
    if (not 0 <= share <= 1 or data.get("completed")
            or freeze > datetime.combine(stage, time.min, timezone.utc)
            or any(k in data for k in ("opening", "form", "record_target", "opinion"))):
        raise ValueError("Expect an unadjusted pre-stage forecast, valid cutoff and share")
    _, matrices = model_inputs(data)
    used = set()
    votes = []
    for ballot in ballots:
        if ballot["stage"] != data["date"]:
            continue
        published = ballot["published"]
        if len(published) == 10:
            end = datetime.combine(date.fromisoformat(published) + timedelta(days=1),
                                   time.min, timezone.utc)
            if end > freeze:
                continue
        elif timestamp(published) >= freeze:
            continue
        identity = ballot["author"].strip().casefold()
        if not identity or identity in used or not ballot["source"].strip():
            raise ValueError("Provide one sourced ballot per unique author")
        used.add(identity)
        roles = allocations(data["seeds"], ballot["card"])[0]
        # 3-0 > ordinary advance > unpicked > 0-3. A tie adds no direction.
        rank = np.array([0, 2, 1, -1])[roles]
        votes.append(np.sign(np.subtract.outer(rank, rank)))
    if not votes or share == 0:
        return data
    # Agreement is not a win probability. Cap unanimous preference at 75%
    # before blending and soften its effect for a single map.
    preference = .5 + .25*np.mean(votes, axis=0)
    models = [dict(m) for m in data["models"]]
    for fmt, matrix in matrices.items():
        signal = expit(logit(preference) * (2/3 if fmt == 1 else 1))
        for m, p in zip(models, matrix):
            m[f"bo{fmt}"] = ((1-share)*p + share*signal).tolist()
    return dict(data, models=models, opinion=dict(count=len(used), share=share,
                                                 lock=freeze.isoformat()))


def review_ballots(forecasts, ballots, lock, *, seed=42, draws=100000,
                   check_seed=331001, check_draws=50000):
    """Pick twice using common random numbers, then compare using a fresh stream."""
    from pickem.evaluation.card_comparison import compare_cards
    from pickem.optimization.optimize import joint_search

    if seed == check_seed:
        raise ValueError("Use an independent comparison seed")
    ballots = list(ballots)
    trial = [opinion_forecast(d, ballots, lock) for d in forecasts]
    original = joint_search(forecasts, draws, seed, 1)["finalists"][0]["card"]
    count = trial[0].get("opinion", {}).get("count", 0)
    candidate = joint_search(trial, draws, seed, 1)["finalists"][0]["card"] if count else original
    check = None
    if any(set(v) != set(original[k]) for k, v in candidate.items()):
        check = compare_cards(trial, original, candidate, seed=check_seed, draws=check_draws)
    switch = bool(check and check["switch"])
    return dict(original=original, candidate=candidate, card=candidate if switch else original,
                switch=switch, comparison=check, opinions=count, lock=lock,
                seed=seed, draws=draws, check_seed=check_seed, check_draws=check_draws)


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    cli = argparse.ArgumentParser(prog="pickem external-signals", description=__doc__)
    cli.add_argument("forecasts", nargs="+", type=Path)
    cli.add_argument("--ballots", type=Path, required=True)
    cli.add_argument("--lock", required=True)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--check-seed", type=int, default=331001)
    cli.add_argument("--draws", type=int, default=100000)
    args = cli.parse_args(argv)
    result = review_ballots([json.loads(path.read_text(encoding="utf-8-sig")) for path in args.forecasts],
                            json.loads(args.ballots.read_text(encoding="utf-8-sig")), args.lock,
                            seed=args.seed, draws=args.draws, check_seed=args.check_seed)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
