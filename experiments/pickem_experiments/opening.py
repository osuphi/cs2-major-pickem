"""Learn a first-round-only correction from strictly historical event debuts."""

import argparse
import json
from collections import defaultdict, deque
from datetime import date
from itertools import groupby
from math import exp, log1p
from pathlib import Path

import numpy as np

from pickem.models.dynamic_strength import history_before
from pickem.models.temporal_features import read_series, team_key


def _team(recent, rating, day):
    totals = [0., 0.]
    exposure = [0., 0.]
    for when, surprise, opening in reversed(recent):
        age = (day - when).days
        if age > 365:
            break
        if opening is not None:
            weight = 2 ** (-age / 120)
            totals[opening] += weight * surprise
            exposure[opening] += weight
    form = sum(totals) / (sum(exposure) + 8)
    # Shrink the difference toward zero if either type of match is rare.
    a, b = exposure
    contrast = 4 * (a * totals[1] - b * totals[0]) / (a * b + 8 * (a + b) + 1)
    gap = min(45, (day - recent[-1][0]).days) if recent else 45
    return np.array([rating, 4 * form, log1p(gap) - 2, contrast])


def _features(x, y, debut_a, debut_b, bo1):
    controls = x - y
    # Isolate the interaction with the opening day from ordinary form.
    opening = np.r_[1., x] * debut_a - np.r_[1., y] * debut_b
    return np.r_[controls, controls[0] * bo1, opening, opening[1] * bo1]


def _fit(x, y, weights):
    x = np.asarray(x)
    weights = np.asarray(weights)
    # Penalize event-specific terms more than baseline controls.
    penalty = np.array([8.] * 5 + [64.] * 6)
    beta = np.zeros(x.shape[1])
    for _ in range(15):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -35, 35)))
        h = (x.T * (weights * p * (1 - p))) @ x + np.diag(penalty)
        step = np.linalg.solve(h, x.T @ (weights * (np.asarray(y) - p)) - penalty * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta


def adjust_openers(data, history, confirmed=()):
    if data.get("completed") or "opening" in data:
        raise ValueError("Start with an unadjusted pre-stage forecast")
    day = date.fromisoformat(data["date"])
    cutoff = date.fromisoformat(data.get("training_cutoff", data["date"]))
    if cutoff > day:
        raise ValueError("Training cutoff cannot follow the stage date")
    teams = [team_key(t) for t in data["seeds"]]
    if len(teams) != 16 or len(set(teams)) != 16:
        raise ValueError("Supply 16 distinct seeds")
    previous = {t for m in confirmed for t in (m.first, m.second)}
    games = history_before(history, confirmed, day)
    recent = defaultdict(lambda: deque(maxlen=150))
    ratings = defaultdict(float)
    seen = set()
    x, y, weights = [], [], []
    for when, group in groupby(games, key=lambda m: m.day):
        group = list(group)
        age = (cutoff - when).days
        vectors = {}
        changes = defaultdict(float)
        pending = []
        for m in group:
            a, b = m.first, m.second
            da, db = ((m.event, t) not in seen if m.event else None for t in (a, b))
            if m.event and 1 < age <= 730 and m.best_of in (1, 3):
                for t in (a, b):
                    if t not in vectors:
                        vectors[t] = _team(recent[t], ratings[t], when)
                x.append(_features(vectors[a], vectors[b], da, db, m.best_of == 1))
                y.append(m.won)
                weights.append(2 ** (-age / 365))
            gap = ratings[a] - ratings[b]
            surprise = m.won - 1 / (1 + exp(-gap))
            for t, residual, debut in ((a, surprise, da), (b, -surprise, db)):
                changes[t] += .14 * residual
                pending.append((t, m.event, residual, debut))
        for t, event, residual, debut in pending:
            recent[t].append((when, residual, debut))
            if event:
                seen.add((event, t))
        for team, change in changes.items():
            ratings[team] += change
    if len(y) < 300 or len(set(y)) < 2:
        raise ValueError("At least 300 historical series with event IDs and both outcomes required")
    beta = _fit(x, y, weights)
    field = {t: _team(recent[t], ratings[t], day) for t in teams}
    shifts = []
    for a, b in zip(teams[:8], teams[8:]):
        row = _features(field[a], field[b], a not in previous, b not in previous,
                        not data.get("all_bo3", False))
        # The supplied prior already includes overall strength and recent form.
        shifts.append(float(row[5:] @ beta[5:]))
    return dict(data, opening=shifts, opening_fit={"games": len(y), "returning": sorted(previous & set(teams))})


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pickem opening", description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--confirmed", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = adjust_openers(json.loads(args.forecast.read_text(encoding="utf-8-sig")),
                             read_series(args.history), read_series(args.confirmed) if args.confirmed else ())
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
