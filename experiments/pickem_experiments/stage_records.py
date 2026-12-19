"""Roster-aware stage uncertainty and a direct six-record Swiss forecast."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from pickem.models.dynamic_strength import Rating, history_before, update_day
from pickem.models.lineup_net import Lineups
from pickem.swiss.swiss_sampling import RECORDS, SLOTS
from pickem.models.temporal_features import read_series, team_key


class Ratings:
    """Inflate prior variance once per observed lineup change. Preserve the prior mean."""

    def __init__(self, book):
        self.book = book
        self.ratings = defaultdict(Rating)
        self.squads = {}
        self.last = None

    def prior(self, team, day, overrides):
        rank = self.book.lookup(team, day, {})
        five = overrides.get(team, rank[2] if rank else None)
        if not five or len(five) != 5 or "" in five:
            five = None
        old = self.squads.get(team)
        level, var = self.ratings[team].prior(day)
        if five and old:
            var += (1 - var) * (1 - len(old & five) / 5)
        return level, var, five, rank

    def update(self, day, group):
        if self.last is not None and day <= self.last:
            raise ValueError("History must be processed one complete day at a time")
        for team in {t for g in group for t in (g.first, g.second)}:
            mu, var, five, _ = self.prior(team, day, {})
            r = self.ratings[team]
            r.level, r.variance, r.last = mu, var, day
            if five:
                self.squads[team] = five
        update_day(self.ratings, group, day)
        self.last = day

    def field(self, teams, day, overrides):
        if self.last and self.last >= day:
            raise ValueError("Team features must predate the stage")
        values = [self.prior(t, day, overrides) for t in teams]
        level = np.array([v[0] for v in values])
        sd = np.sqrt([v[1] for v in values])
        points = np.array([v[3][0][1] if v[3] else np.nan for v in values])
        if np.isfinite(points).any():
            points = np.nan_to_num(points, nan=float(np.nanmean(points)))
        else:
            points[:] = 0.
        x = np.column_stack([level, points, sd])
        return x - x.mean(axis=0), .7 * sd


def swiss_labels(games):
    """Keep stages with a verifiable same-record path through 33 distinct pairings."""
    if len(games) != 33 or len({frozenset((m.first, m.second)) for m in games}) != 33:
        return None
    records = defaultdict(lambda: (0, 0))
    for _, group in groupby(sorted(games, key=lambda m: (m.day, m.key)), key=lambda m: m.day):
        pending = list(group)
        # Within-day times may be missing. Only accept a provably legal ordering.
        while pending:
            possible = [m for m in pending if records[m.first] == records[m.second]
                        and max(records[m.first]) < 3]
            if not possible:
                return None
            m = min(possible, key=lambda g: sum(records[g.first]))
            pending.remove(m)
            w, l = records[m.first]
            records[m.first] = w + m.won, l + 1 - m.won
            records[m.second] = w + 1 - m.won, l + m.won
    if len(records) != 16 or any(max(v) != 3 for v in records.values()):
        return None
    labels = {t: 5-l if w == 3 else w for t, (w, l) in records.items()}
    if Counter(labels.values()) != dict(enumerate(SLOTS)):
        return None
    return labels


def stages(history, allowed):
    events = defaultdict(list)
    for m in history:
        if m.event and m.event in allowed:
            events[m.event].append(m)
    for name, games in events.items():
        games.sort(key=lambda g: (g.day, g.key))
        if len(games) < 33 or (len(games) > 33 and games[32].day == games[33].day):
            continue
        labels = swiss_labels(games[:33])
        if labels:
            yield name, games[0].day, games[32].day, labels


def training_rows(history, book, allowed, cutoff):
    past = sorted((m for m in history if m.day < cutoff-timedelta(days=1)), key=lambda m: (m.day, m.key))
    selected = sorted(stages(past, allowed), key=lambda s: s[1])
    state = Ratings(book)
    days = iter((d, list(group)) for d, group in groupby(past, key=lambda m: m.day))
    current = next(days, None)
    for name, start, end, labels in selected:
        while current and current[0] < start-timedelta(days=1):
            state.update(*current)
            current = next(days, None)
        teams = sorted(labels)
        features, _ = state.field(teams, start, {})
        yield name, end, features, np.array([labels[t] for t in teams])


# Ordered finish, plus a symmetric effect on extreme records. No team identifiers.
ORDER = np.arange(6) - 2.5
EXTREME = abs(ORDER) - 1.5


def design(x):
    return np.stack((x[..., 0, None]*ORDER, x[..., 1, None]*ORDER,
                     x[..., 2, None]*EXTREME), axis=-1)


def fit(rows, cutoff):
    prior = [r for r in rows if r[1] < cutoff-timedelta(days=1)]
    if len(prior) < 4:
        return None
    x = design(np.concatenate([r[2] for r in prior]))
    y = np.concatenate([r[3] for r in prior])

    def objective(beta):
        logits = np.log(SLOTS) + x @ beta
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -logp[np.arange(len(y)), y].sum() + 4 * (beta @ beta)
        residual = np.exp(logp)
        residual[np.arange(len(y)), y] -= 1
        return loss, np.einsum("ij,ijk->k", residual, x) + 8*beta

    result = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def distribution(features, beta):
    """Balance expected counts to 2,3,3,3,3,2 using iterative proportional fitting."""
    logits = design(features) @ beta
    p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    for _ in range(200):
        p *= SLOTS / p.sum(axis=0)
        p /= p.sum(axis=1, keepdims=True)
        if np.max(abs(p.sum(axis=0) - SLOTS)) < 1e-9:
            return p
    raise ArithmeticError("Failed to balance Swiss record totals")


def forecast(data, history, book, rows, confirmed=(), rosters=(), *, mode="both"):
    if mode not in ("variance", "records", "both"):
        raise ValueError("Unknown stage mode")
    if data.get("completed") or "form" in data or "record_target" in data:
        raise ValueError("Supply a pre-stage forecast without prior form or record adjustment")
    day = date.fromisoformat(data["date"])
    cutoff = date.fromisoformat(data.get("training_cutoff", data["date"]))
    if cutoff > day:
        raise ValueError("Training cutoff cannot follow stage date")
    teams = list(map(team_key, data["seeds"]))
    if len(teams) != 16 or len(set(teams)) != 16 or "" in teams:
        raise ValueError("Expected 16 distinct seeds")
    overrides = {}
    for row in rosters:
        team = team_key(row["team"])
        five = frozenset(map(team_key, row["players"]))
        if (date.fromisoformat(row["published"]) >= day or team not in teams or team in overrides
                or len(five) != 5 or len(row["players"]) != 5 or "" in five):
            raise ValueError("Invalid or late confirmed roster")
        overrides[team] = five
    state = Ratings(book)
    games = history_before(history, confirmed, day)
    for when, group in groupby(games, key=lambda m: m.day):
        state.update(when, list(group))
    features, sd = state.field(teams, day, overrides)
    result = dict(data)
    if mode != "records":
        result["form"] = dict(sd=sd.tolist(), samples=256, seed=1729)
    if mode != "variance":
        beta = fit(rows, cutoff)
        result["record_fit_count"] = sum(r[1] < cutoff-timedelta(days=1) for r in rows)
        if beta is not None:
            result["record_target"] = distribution(features, beta).tolist()
            result["record_columns"] = list(RECORDS)
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem stage-records", description=__doc__)
    cli.add_argument("input", type=Path)
    for option in ("history", "output", "events", "lineups", "confirmed", "stage"):
        cli.add_argument("--"+option, type=Path, required=option in ("history", "output"))
    cli.add_argument("--mode", choices=("variance", "records", "both"), default="both")
    args = cli.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    stage = json.loads(args.stage.read_text(encoding="utf-8-sig")) if args.stage else data
    if (stage["date"] != data["date"] or stage["seeds"] != data["seeds"]
            or stage.get("training_cutoff", stage["date"]) != data.get("training_cutoff", data["date"])):
        cli.error("Stage date, training cutoff and seeds must match the forecast")
    book = Lineups(args.lineups, stage.get("ranking_aliases"))
    games = read_series(args.history)
    rows = []
    if args.mode != "variance":
        if not args.events:
            cli.error("Specify --events with a JSON array of permitted training event names")
        allowed = json.loads(args.events.read_text(encoding="utf-8-sig"))
        if not isinstance(allowed, list) or not all(isinstance(v, str) and v.strip() for v in allowed):
            cli.error("Expected an array of event names")
        cutoff = date.fromisoformat(data.get("training_cutoff", data["date"]))
        rows = list(training_rows(games, book, set(allowed), cutoff))
    confirmed = read_series(args.confirmed) if args.confirmed else []
    result = forecast(data, games, book, rows, confirmed, stage.get("rosters", []), mode=args.mode)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
