"""Fit pre-stage models and write matchup matrices consumable by both scoring tools."""

import argparse
import json
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from pickem.models.dynamic_strength import anchor_groups, dynamic_forecast
from pickem.models.lineup_net import Lineups, build, train
from pickem.models.player_stats import elite_forecast, read_stats
from pickem.models.roster_strength import roster_forecast
from pickem.models.temporal_features import CURRENT_MAPS, Series, map_key, read_series, team_key
from pickem.models.window_elo import window_forecasts


def forecast(args):
    stage = json.loads(args.stage.read_text(encoding="utf-8-sig"))
    teams = stage["seeds"]
    if len(teams) != 16 or len({team_key(t) for t in teams}) != 16:
        raise ValueError("Supply 16 distinct seeds")
    day = date.fromisoformat(stage["date"])
    all_bo3 = stage.get("all_bo3", False)
    if type(all_bo3) is not bool:
        raise ValueError("all_bo3 must be a boolean")
    formats = (3,) if all_bo3 else (1, 3)
    queries = {(a, b, fmt): Series(f"query:{i}:{fmt}", day, "", team_key(a), team_key(b), fmt, 0, ())
               for i, (a, b) in enumerate(combinations(sorted(teams), 2)) for fmt in formats}
    book = Lineups(args.lineups, stage.get("ranking_aliases"))
    pool = tuple(map_key(m) for m in stage.get("map_pool", CURRENT_MAPS))
    if not pool or len(set(pool)) != len(pool):
        raise ValueError("Supply a non-empty map pool with distinct names")
    history = read_series(args.history)
    strength = getattr(args, "strength", "standard")
    stats = getattr(args, "player_stats", None)
    if (strength in ("elite", "player", "increment")) != bool(stats):
        raise ValueError("Use --player-stats only with elite, player or increment and supply it for those modes")
    boxes = read_stats(stats, history) if stats else None
    data = build(history, queries, book,
                 read_series(args.confirmed) if args.confirmed else [], stage.get("rosters", []), pool)
    cutoff = date.fromisoformat(stage.get("training_cutoff", stage["date"]))
    if cutoff > day:
        raise ValueError("Training cutoff must be on or before the stage date")
    if args.window_elo and strength != "standard":
        raise ValueError("Window Elo can only be used with standard strength")
    weights, odds = {}, {}
    if strength != "dynamic":
        predictions, _ = train(data, cutoff, args.train_from)
        weights = {"prior_vrs": .5, "baseline": .25, "adaptive_net": .25}
        odds = {name: dict(zip(queries, predictions[name][~data["observed"]], strict=True)) for name in weights}
    if strength in ("dynamic", "blend", "anchored", "elite", "player", "increment"):
        overrides = {team_key(row["team"]): frozenset(team_key(p) for p in row["players"])
                     for row in stage.get("rosters", [])}
    if strength in ("dynamic", "blend", "anchored"):
        odds["dynamic"] = dynamic_forecast(data["history"], queries, book, data["confirmed_history"],
                                           overrides, cutoff, args.train_from)
        if strength == "anchored":
            standard = {k: sum(w * odds[name][k] for name, w in weights.items()) for k in queries}
            qualified = [team_key(t) for t in stage.get("qualifiers", [])]
            odds = {"anchored": anchor_groups(queries, odds["dynamic"], standard, qualified)}
            weights = {"anchored": 1.}
        else:
            weights = {name: weight * .5 for name, weight in weights.items()}
            weights["dynamic"] = .5 if strength == "blend" else 1.
    if args.window_elo:
        extra, _ = window_forecasts(data, book, odds["prior_vrs"], args.window_elo)
        odds = {"window_elo_vrs_blend": extra["window_elo_vrs_blend"]}
        weights = {"window_elo_vrs_blend": 1.0}
    models = []
    for name, values in odds.items():
        model = {"name": name, "weight": weights[name]}
        for fmt in formats:
            matrix = np.full((16, 16), .5)
            for (a, b, f), p in values.items():
                if fmt == f:
                    i, j = teams.index(a), teams.index(b)
                    matrix[i, j], matrix[j, i] = p, 1 - p
            model[f"bo{fmt}"] = matrix.tolist()
        models.append(model)
    result = {"date": day.isoformat(), "training_cutoff": cutoff.isoformat(), "map_pool": pool,
              "seeds": teams, "all_bo3": all_bo3, "models": models,
              "cards": stage.get("cards", {}), "completed": stage.get("completed", [])}
    if boxes is not None:
        return elite_forecast(result, history, boxes, book, data["confirmed_history"], overrides,
                              args.train_from, mode=strength)
    if strength in ("roster", "club"):
        return roster_forecast(result, data["history"], book, data["confirmed_history"],
                               stage.get("rosters", []), args.train_from, players=strength == "roster")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem train", description=__doc__)
    for name in ("stage", "history", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--lineups", type=Path, help="Dated ranking and five-player snapshots")
    cli.add_argument("--confirmed", type=Path, help="Confirmed earlier-stage series, JSONL")
    cli.add_argument("--train-from", type=date.fromisoformat, default=date.min)
    cli.add_argument("--player-stats", type=Path, help="High-level series with complete per-map player data")
    cli.add_argument("--strength", choices=("standard", "dynamic", "blend", "anchored", "roster", "club",
                                           "elite", "player", "increment"),
                     default="standard", help="Select a pre-stage strength estimator")
    cli.add_argument("--window-elo", choices=("opening", "later"), help="Use the optional windowed Elo/VRS blend")
    args = cli.parse_args(argv)
    args.output.write_text(json.dumps(forecast(args), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
