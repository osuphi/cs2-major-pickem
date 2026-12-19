"""Optional high-level tournament calibration with pregame player box scores."""

import json
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations, groupby
from math import isfinite

import numpy as np
from scipy.special import expit

from pickem.models.dynamic_strength import Rating, _fit, _vector, history_before, update_day
from pickem.models.temporal_features import map_key, team_key


def _validate(row, game):
    a, b = team_key(row["first"]), team_key(row["second"])
    reverse = a == game.second
    if ({a, b} != {game.first, game.second} or date.fromisoformat(row["date"]) != game.day
            or game.best_of != row["best_of"] or row["won"] != (game.won ^ reverse)):
        raise ValueError("Series identity or result mismatch")
    results = {}
    for box in row["maps"]:
        name = map_key(box["map"])
        x, y = box["score"]
        teams = box["teams"]
        if (not name or name in results or type(x) != int or type(y) != int or min(x, y) < 0
                or x == y or len(teams) != 2 or any(len(t) != 5 for t in teams)):
            raise ValueError("Invalid map or team size")
        results[name] = int((x > y) ^ reverse)
        ids = set()
        for team in teams:
            handles = set()
            for pid, nick, k, d, assists, adr, kast in team:
                nick = team_key(nick)
                if (not isinstance(pid, str) or not pid.strip() or pid in ids or not nick or nick in handles
                        or any(type(v) != int or not 0 <= v <= 5 * (x+y) for v in (k, d, assists))
                        or d > x+y or not (isfinite(adr) and 0 <= adr <= 500 and 0 <= kast <= 100)):
                    raise ValueError("Invalid player identity or statistic")
                ids.add(pid)
                handles.add(nick)
    target = game.best_of // 2 + 1
    wins = sum(results.values())
    if (max(wins, len(results)-wins) != target or (wins == target) != game.won
            or (game.maps and dict(game.maps) != results)):
        raise ValueError("Incomplete or conflicting maps")


def read_stats(path, history):
    """Only games with complete player rows belong to this training cohort."""
    games = {g.key: g for g in history}
    boxes = {}
    with path.open(encoding="utf-8-sig") as src:
        for i, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = "history:" + str(row["id"])
                if key in boxes:
                    raise ValueError("Repeated series")
                _validate(row, games[key])
                boxes[key] = row
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                raise ValueError(f"Invalid box scores on line {i}: {e}") from e
    return boxes


class Players:
    def __init__(self, book):
        self.book = book
        self.logs = defaultdict(list)
        self.ids = defaultdict(set)
        self.latest = {}

    def record(self, day, row, levels):
        for t, other, index in (("first", "second", 0), ("second", "first", 1)):
            team, opponent = team_key(row[t]), team_key(row[other])
            for box in row["maps"]:
                rounds = sum(box["score"])
                lineup = set()
                for pid, nick, k, d, assists, adr, kast in box["teams"][index]:
                    self.ids[team_key(nick)].add(pid)
                    lineup.add(pid)
                    # Centre at neutral values before shrinking toward the prior.
                    self.logs[pid].append((day, ((k-d)/rounds, (adr-75)/100, kast/100-.70,
                                                 assists/rounds-.2, levels[opponent])))
                when, last = self.latest.get(team, (None, None))
                # Do not guess which five finished a day with substitutions.
                self.latest[team] = day, lineup if when != day or last == lineup else None

    def starters(self, team, day, override):
        names = override
        if names is None:
            i = bisect_left(self.book.published, day) - 1
            ranked = self.book.lookup(team, day, {})
            when, lineup = self.latest.get(team, (None, None))
            if when and (day-when).days <= 42 and (not ranked or when >= self.book.asof[i]):
                return lineup or set()
            names = ranked[2] if ranked else ()
        if len(names) != 5:
            return set()
        return {next(iter(self.ids[n])) for n in names if len(self.ids[n]) == 1}

    def features(self, team, day, override=None):
        values = []
        for pid in sorted(self.starters(team, day, override)):
            total = np.zeros(5)
            mass = 0.
            for when, stats in reversed(self.logs[pid]):
                age = (day-when).days
                if age > 240:
                    break
                if age > 0:
                    weight = 2 ** (-age/60)
                    mass += weight
                    total += weight * np.asarray(stats)
            if mass >= 1:
                values.append(total / (8 + mass))
        if len(values) < 3:
            return None
        kd = [v[0] for v in values]
        return np.r_[np.sum(values, axis=0) / 5, max(kd), min(kd)]


@dataclass
class Sample:
    day: date
    team: list
    players: np.ndarray | None
    won: int


def difference(a, b):
    return None if a is None or b is None else a-b


def build_samples(history, boxes, book):
    """Consume a sorted history through the forecast horizon. Batch all same-day results."""
    ratings = defaultdict(Rating)
    players = Players(book)
    samples = []
    for day, group in groupby(history, key=lambda m: m.day):
        games = list(group)
        cohort = [m for m in games if m.key in boxes]
        for m in cohort:
            a, b = m.first, m.second
            base = _vector(ratings[a].features(day), ratings[b].features(day),
                           book.lookup(a, day, {}), book.lookup(b, day, {}), m.best_of)
            delta = difference(players.features(a, day), players.features(b, day))
            samples.append(Sample(day, base, delta, m.won))
        for m in cohort:
            levels = {t: ratings[t].prior(day)[0] for t in (m.first, m.second)}
            players.record(day, boxes[m.key], levels)
        update_day(ratings, games, day)
    return samples, ratings, players


def fit(samples, cutoff, start=date.min):
    start = max(start, cutoff-timedelta(days=730))
    train = [r for r in samples if start <= r.day < cutoff-timedelta(days=1)]
    if len(train) < 100 or len({r.won for r in train}) < 2:
        return None, None
    labels = np.array([r.won for r in train])
    weights = [2 ** (-(cutoff-r.day).days/365) for r in train]
    base = _fit([r.team for r in train], labels, weights)
    if sum(r.players is not None for r in train) < 100:
        return base, None
    full = _fit([np.r_[r.team, r.players if r.players is not None else np.zeros(7)]
                 for r in train], labels, weights)
    return base, full


def predict(models, team, players):
    base, full = models
    if base is None:
        return None, None
    p = float(expit(base @ team))
    if full is None or players is None:
        return p, p
    return p, float(expit(full @ np.r_[team, players]))


def correction_weight(samples, cutoff, start=date.min):
    """Walk-forward Brier fit for the player increment, with one unit of ridge."""
    rows = [s for s in samples if start <= s.day < cutoff - timedelta(days=1)]
    numerator, denominator = 0., 1.
    for month, group in groupby(rows, key=lambda s: s.day.replace(day=1)):
        models = fit(rows, month, start)
        if models[1] is None:
            continue
        for row in group:
            p, q = predict(models, row.team, row.players)
            numerator += (row.won-p) * (q-p)
            denominator += (q-p)**2
    return min(1., max(0., numerator / denominator))


def elite_forecast(data, history, boxes, book, confirmed, overrides, start=date.min, mode="player"):
    """Blend an independent tournament fit into a fresh standard forecast in place."""
    day = date.fromisoformat(data["date"])
    cutoff = date.fromisoformat(data["training_cutoff"])
    if cutoff > day:
        raise ValueError("Training cutoff must not follow the stage")
    rows = history_before(history, confirmed, day)
    # A confirmed result can replace a historical match but supplies no player data.
    skip = {g.key for g in confirmed}
    usable = {k: v for k, v in boxes.items() if k not in skip}
    samples, ratings, players = build_samples(rows, usable, book)
    models = fit(samples, cutoff, start)
    if models[0] is None:
        return data
    if mode not in ("elite", "player", "increment"):
        raise ValueError("Invalid player model")
    if mode == "increment":
        weight = correction_weight(samples, cutoff, start)
        if not weight:
            return data
    teams = list(map(team_key, data["seeds"]))
    form = {t: players.features(t, day, overrides.get(t)) for t in teams}
    for i, j in combinations(range(len(teams)), 2):
        a, b = teams[i], teams[j]
        delta = difference(form[a], form[b]) if mode != "elite" else None
        for fmt in ((3,) if data["all_bo3"] else (1, 3)):
            base = _vector(ratings[a].features(day), ratings[b].features(day),
                           book.lookup(a, day, overrides), book.lookup(b, day, overrides), fmt)
            p, q = predict(models, base, delta)
            if mode == "increment" and p == q:
                continue
            for model in data["models"]:
                mat = model[f"bo{fmt}"]
                if mode == "increment":
                    mat[i][j] = min(.999, max(.001, mat[i][j] + weight * (q-p)))
                else:
                    mat[i][j] = (mat[i][j] + q) / 2
                mat[j][i] = 1 - mat[i][j]
    return data
