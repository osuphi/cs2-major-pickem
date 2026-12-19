"""Optional Major veto and common team form scenarios for Swiss forecasts."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np


def expand_form(prior, probabilities, sd, samples=256, seed=1729, *, opening_bo=1):
    """One team effect per stage. Calibrate each pair to its pre-stage marginal."""
    sd = np.asarray(sd, dtype=float)
    if sd.shape not in ((), (16,)) or not np.all(np.isfinite(sd) & (sd >= 0) & (sd <= 1)):
        raise ValueError("Use one form deviation or 16 seed-ordered deviations between 0 and 1")
    if type(samples) is not int or not 32 <= samples <= 2048 or samples % 2:
        raise ValueError("Use an even number of form scenarios from 32 to 2048")
    if not np.any(sd):
        return prior, probabilities
    # Orthogonal columns prevent accidental correlation between unrelated teams.
    z, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(samples // 2, 16)))
    form = np.vstack((z, -z)) * (samples // 2) ** .5 * sd
    i, j = np.triu_indices(16, 1)
    adjusted = {}
    for fmt, matrix in probabilities.items():
        change = (form[:, i] - form[:, j]) * (1 if (fmt or opening_bo) == 1 else 1.5)
        target = matrix[:, None, i, j]
        p = np.clip(target, 1e-14, 1 - 1e-14)
        intercept = np.log(p / (1 - p))
        for _ in range(15):
            q = 1 / (1 + np.exp(-(intercept + change)))
            error = q.mean(axis=1, keepdims=True) - p
            if np.abs(error).max() < 1e-13:
                break
            intercept -= error / (q * (1 - q)).mean(axis=1, keepdims=True)
        else:
            raise ArithmeticError("Unable to calibrate form scenarios")
        q = np.where((target == 0) | (target == 1), target, q)
        expanded = np.full((len(prior), samples, 16, 16), .5)
        expanded[:, :, i, j] = q
        expanded[:, :, j, i] = 1 - q
        adjusted[fmt] = expanded.reshape(-1, 16, 16)
    return np.repeat(prior / samples, samples), adjusted


def major_veto(first, second, fmt):
    """Average both choices of Team A. Return last-map or played-set probabilities."""
    from pickem.models.map_pool import ORDERS, SET_ID

    if fmt not in (1, 3):
        raise ValueError("Swiss series must be BO1 or BO3")
    total = np.zeros(len(ORDERS))
    for (_, x, a), (_, y, b) in ((first, second), (second, first)):
        steps = (a, a, b, b, b, a) if fmt == 1 else (a, b, x, y, b, a)
        prob = np.full(len(ORDERS), .5)
        for k, weights in enumerate(steps):
            prob *= weights[ORDERS[:, k]] / weights[ORDERS[:, k:]].sum(axis=1)
        total += prob
    return np.bincount(ORDERS[:, -1] if fmt == 1 else SET_ID[3], total)


def adjust_maps(data, history):
    """Condition a frozen prior on historical map preferences once, before round one."""
    from pickem.models.map_pool import series_chance
    from pickem.models.temporal_features import map_key, team_key

    day = date.fromisoformat(data["date"])
    if data.get("swiss_veto") or data.get("completed"):
        raise ValueError("Adjust only an unmodified pre-stage forecast")
    if history.last_day and history.last_day >= day:
        raise ValueError("Use only history strictly before the stage")
    pool = [map_key(m) for m in data["map_pool"]]
    teams = [team_key(t) for t in data["seeds"]]
    if len(pool) != 7 or len(set(pool)) != 7 or not all(pool):
        raise ValueError("Supply seven distinct active maps")
    if len(teams) != 16 or len(set(teams)) != 16:
        raise ValueError("Supply 16 distinct teams")
    profiles = [history.maps.profile(t, day, pool) for t in teams]
    models = [m.copy() for m in data["models"]]
    for fmt in ((3,) if data.get("all_bo3") else (1, 3)):
        key = f"bo{fmt}"
        matrix = np.array([m[key] for m in models], dtype=float)
        for i, j in zip(*np.triu_indices(16, 1)):
            delta = profiles[i][0] - profiles[j][0]
            if not np.any(delta):
                continue
            p = matrix[:, i, j]
            # Invert 3q^2 - 2q^3 before applying map-specific log-odds.
            q = p if fmt == 1 else .5 + np.sin(np.arcsin(2 * p - 1) / 3)
            odds = q[:, None] * np.exp(delta)
            maps = odds / (1 - q[:, None] + odds)
            weights = major_veto(profiles[i], profiles[j], fmt)
            win = maps @ weights if fmt == 1 else series_chance(maps, weights, 3)
            win = np.where((p == 0) | (p == 1), p, np.clip(win, 0, 1))
            matrix[:, i, j], matrix[:, j, i] = win, 1 - win
        for m, values in zip(models, matrix):
            m[key] = values.tolist()
    return dict(data, models=models, swiss_veto=True)


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem swiss-forecast", description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--history", type=Path, help="Enable map adjustment from historical JSONL")
    cli.add_argument("--form-sd", type=float, default=0)
    cli.add_argument("--samples", type=int, default=256)
    cli.add_argument("--seed", type=int, default=1729)
    args = cli.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if args.history:
        from pickem.playoffs.knockout import KnockoutHistory
        from pickem.models.temporal_features import read_series
        history = KnockoutHistory()
        cutoff = date.fromisoformat(data["date"])
        history.extend(m for m in read_series(args.history) if m.day < cutoff)
        data = adjust_maps(data, history)
    if args.form_sd:
        data["form"] = dict(sd=args.form_sd, samples=args.samples, seed=args.seed)
    from pickem.swiss.exact_swiss import sample_outcomes
    sample_outcomes(data, 1, 0)
    args.output.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
