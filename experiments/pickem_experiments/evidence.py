"""Pre-stage Swiss map and opening-market experiments with frozen inputs."""

import argparse
import json
from datetime import date, datetime, time, timezone
from functools import lru_cache
from math import comb, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from pickem.models.dynamic_strength import history_before
from pickem.swiss.exact_swiss import model_inputs
from pickem.playoffs.knockout import KnockoutHistory
from pickem.models.map_pool import MapHistory
from pickem.swiss.swiss_forecast import adjust_maps
from pickem.models.temporal_features import read_series, team_key


@lru_cache(maxsize=2048)
def round_signal(a, b):
    """Smoothed round share on a BO25 scale. A margin feature, not a live win probability."""
    p = (a + .5) / (a + b + 1)
    return sum(comb(25, k) * p**k * (1-p)**(25-k) for k in range(13, 26))


class RoundHistory(MapHistory):
    def __init__(self, detailed=False):
        super().__init__()
        self.detailed = detailed

    def observations(self, match):
        if not match.round_scores:
            return match.maps
        detail = {name: values for name, *values in match.regulation} if self.detailed else {}
        result = []
        for (name, won), (a, b) in zip(match.maps, match.round_scores, strict=True):
            margin = round_signal(a, b)
            if name in detail:
                x, y, k, d = detail[name]
                if x+y >= 8 and k+d >= .8*(x+y):
                    # Only half the margin component uses non-pistol rounds and first kills.
                    margin = .5 * margin + .25 * (round_signal(x, y) + round_signal(k, d))
            result.append((name, .5 * (won + margin)))
        return result


def before_stage(history, confirmed, day):
    """Keep scored maps on verified earlier-stage matches when stable IDs agree."""
    by_id = {m.key: m for m in history}
    verified = []
    for m in confirmed:
        source = by_id.get(m.key, m)
        if ((m.day, m.first, m.second, m.best_of, m.won) !=
                (source.day, source.first, source.second, source.best_of, source.won)
                or (m.maps and source.maps and dict(m.maps) != dict(source.maps))):
            raise ValueError(f"Confirmed series conflicts with history: {m.key}")
        verified.append(source if source.maps else m)
    return history_before(history, verified, day)


def map_forecast(data, history, confirmed=(), mode="bp"):
    if "opening" in data or "market_pairs" in data:
        raise ValueError("Apply the map adjustment before the opening adjustment")
    if mode not in ("bp", "margin", "detail"):
        raise ValueError("Unknown map model")
    state = KnockoutHistory()
    if mode != "bp":
        state.maps = RoundHistory(detailed=mode == "detail")
    state.extend(before_stage(history, confirmed, date.fromisoformat(data["date"])))
    return dict(adjust_maps(data, state), map_evidence=mode)


def timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("Quote, start and lock times require explicit UTC offsets")
    return stamp.astimezone(timezone.utc)


def opening_market(data, quotes, lock):
    """Apply a 50% blend to a verified opening pair only, preserving the model mixture."""
    if data.get("completed") or "opening" in data or "form" in data or "market_pairs" in data:
        raise ValueError("Apply market quotes once, before any opening or form adjustment")
    horizon = datetime.combine(date.fromisoformat(data["date"]), time.min, timezone.utc)
    freeze = timestamp(lock)
    if freeze > horizon:
        raise ValueError("Use the earlier of ticket lock and 00:00 UTC on the stage date")
    weights, matrices = model_inputs(data)
    names = [team_key(x) for x in data["seeds"]]
    if len(set(names)) != 16:
        raise ValueError("Ambiguous team names")
    fmt = 3 if data.get("all_bo3", False) else 1
    first = matrices[fmt]
    books = [{} for _ in range(8)]
    for row in quotes:
        if row["stage"] != data["date"] or row["phase"] != "prematch":
            continue
        observed, start = timestamp(row["captured_at"]), timestamp(row["starts_at"])
        if observed >= freeze or observed >= start:
            continue
        if (start.date() != horizon.date() or row["market"] != "match_moneyline"
                or row["best_of"] != fmt):
            continue
        a, b = (names.index(team_key(row[k])) for k in ("first", "second"))
        if abs(a-b) != 8:
            raise ValueError("Quotes must be for opening pairs only")
        i = min(a, b)
        x, y = float(row["decimal_first"]), float(row["decimal_second"])
        book = row["source"].strip()
        if not book or not all(isfinite(v) and v > 1 for v in (x, y)):
            raise ValueError("Invalid decimal odds or provider")
        p = y / (x + y) if i == a else x / (x + y)
        previous = books[i].get(book)
        if previous and observed == previous[0] and previous[1] != p:
            raise ValueError("Conflicting simultaneous quotes")
        if previous is None or observed > previous[0]:
            books[i][book] = observed, p

    shifts, applied = [0.] * 8, []
    for i, values in enumerate(books):
        if not values:
            continue
        p = first[:, i, i+8]
        market = median(v for _, v in values.values())
        target = .5 * (float(weights @ p) + market)
        lo, hi = -30., 30.
        for _ in range(48):
            mid = (lo + hi) / 2
            num = p * np.exp(mid)
            mixed = float(weights @ (num / (1-p+num)))
            if mixed < target:
                lo = mid
            else:
                hi = mid
        if abs(mixed - target) > 1e-8:
            raise ValueError("Cannot blend a deterministic prior with these odds")
        shifts[i] = mid
        applied.append(dict(seed=i+1, providers=len(values), market=market, target=target))
    return dict(data, opening=shifts, market_pairs=applied, market_lock=freeze.isoformat()) if applied else data


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem evidence", description=__doc__)
    cli.add_argument("forecast", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--history", type=Path)
    cli.add_argument("--confirmed", type=Path)
    cli.add_argument("--mode", choices=("bp", "margin", "detail"))
    cli.add_argument("--quotes", type=Path)
    cli.add_argument("--lock")
    args = cli.parse_args(argv)
    if bool(args.quotes) != bool(args.lock) or bool(args.history) != bool(args.mode):
        cli.error("Pair --quotes with --lock and --history with --mode")
    if (not args.history and not args.quotes) or (args.confirmed and not args.history):
        cli.error("Supply history for map adjustment or quotes for opening adjustment")
    result = json.loads(args.forecast.read_text(encoding="utf-8-sig"))
    if args.history:
        known = read_series(args.confirmed) if args.confirmed else []
        result = map_forecast(result, read_series(args.history), known, args.mode)
    if args.quotes:
        with args.quotes.open(encoding="utf-8-sig") as src:
            result = opening_market(result, (json.loads(line) for line in src if line.strip()), args.lock)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
