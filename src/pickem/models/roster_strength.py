"""Roster-aware Bradley-Terry estimates with forward-only probability calibration."""

from bisect import bisect_left
from collections import Counter
from datetime import date, timedelta
from itertools import combinations
from math import log

import numpy as np
from scipy.sparse import vstack
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from pickem.models.dynamic_strength import history_before
from pickem.models.temporal_features import team_key


class RosterFeatures:
    """Use dated, unique names. Never transfer a shared handle across teams."""

    def __init__(self, book, players=True):
        self.book = book
        self.players = players
        self.ambiguous = []
        for table in book.tables:
            counts = Counter(p for _, _, squad in table.values() for p in squad)
            self.ambiguous.append({p for p, n in counts.items() if n > 1})
        self.cache = {}

    def at(self, team, day, override=None):
        i = bisect_left(self.book.published, day) - 1
        if i < 0 or (day - self.book.asof[i]).days > 42:
            i = -1
        key = team, i, override
        if key in self.cache:
            return self.cache[key]
        row = self.book.tables[i].get(team) if i >= 0 else None
        squad = override if override is not None else (row[2] if row else None)
        if not self.players or not squad or len(squad) != 5 or "" in squad:
            vector = {("team", team): 1.}
        else:
            # Keep some credit with the club, transfer individual and pair history
            # with the starters. A new five cannot inherit a full team's rating.
            handles = [(team if i < 0 or p in self.ambiguous[i] else "", p) for p in sorted(squad)]
            vector = {("team", team): .45}
            vector.update({("player", p): .32 for p in handles})
            vector.update({("pair", a, b): .17 for a, b in combinations(handles, 2)})
        self.cache[key] = vector, row
        return vector, row


def _difference(first, second, scale):
    delta = {k: scale * v for k, v in first.items()}
    for k, v in second.items():
        delta[k] = delta.get(k, 0.) - scale * v
    return delta


def _fit_ratings(rows, day, features, overrides, confirmed):
    # Use a starter override only for explicitly confirmed event results after
    # the announcement. The archived games keep their own dated rosters.
    def side(m, team):
        entry = overrides.get(team)
        squad = entry[1] if entry and m.key in confirmed and entry[0] < m.day else None
        return features.at(team, m.day, squad)[0]

    games = [m for m in rows if 0 < (day - m.day).days <= 365]
    if len(games) < 100 or len({m.won for m in games}) < 2:
        return None
    vec = DictVectorizer(sort=False)
    raw = vec.fit_transform(_difference(side(m, m.first), side(m, m.second), 1.) for m in games)
    scales = np.array([{1: .7, 3: 1., 5: 1.2}[m.best_of] for m in games])
    x = raw.multiply(scales[:, None]).tocsr()
    w = np.array([2 ** (-(day - m.day).days / 75) for m in games])
    model = LogisticRegression(C=1., fit_intercept=False, max_iter=150, tol=1e-6)
    model.fit(x, [m.won for m in games], sample_weight=w)
    coefficients = dict(zip(vec.feature_names_, model.coef_[0]))
    # Fit a separate round-share signal, never pretend the rounds are extra series.
    # Give each map equal exposure so overtime cannot dominate the estimate.
    margins = {}
    scored = [i for i, m in enumerate(games) if m.round_scores]
    if len(scored) >= 100:
        shares = np.array([np.mean([a / (a + b) for a, b in games[i].round_scores]) for i in scored])
        exposure = w[scored] * np.array([len(games[i].round_scores) for i in scored])
        design = raw[scored]
        rounds = LogisticRegression(C=.2, fit_intercept=False, max_iter=150, tol=1e-6)
        rounds.fit(vstack([design, design]), np.repeat([1, 0], len(scored)),
                   sample_weight=np.r_[exposure * shares, exposure * (1 - shares)])
        margins = dict(zip(vec.feature_names_, rounds.coef_[0]))

    def strength(team):
        entry = overrides.get(team)
        vector, row = features.at(team, day, entry[1] if entry else None)
        return (sum(v * coefficients.get(k, 0.) for k, v in vector.items()), row,
                sum(v * margins.get(k, 0.) for k, v in vector.items()))
    return strength


def _match(a, b, fmt):
    if a[1] is None or b[1] is None:
        return None
    # Rankings are log ranks (smaller is better) and points in units of 400.
    x = [a[0] - b[0], a[1][1] - b[1][1], b[1][0] - a[1][0], 5 * (a[2] - b[2])]
    return x + (x if fmt == 1 else [0.] * len(x))


def _calibrate(rows, cutoff, features):
    """Use disjoint validation blocks, with a frozen forecast at each block start."""
    samples, labels, weights = [], [], []
    blocks = 0
    for j in range(6, 0, -1):
        start = cutoff - timedelta(days=28 * j + 1)
        end = start + timedelta(days=28)
        before = [m for m in rows if (start - m.day).days > 1]
        if not before or start <= features.book.published[0]:
            continue
        rating = _fit_ratings(before, start, features, {}, set())
        if rating is None:
            continue
        field = {}
        count = 0
        for m in rows:
            if start <= m.day < end and m.best_of in (1, 3):
                for t in (m.first, m.second):
                    if t not in field:
                        field[t] = rating(t)
                a, b = field[m.first], field[m.second]
                x = _match(a, b, m.best_of)
                if x is not None:
                    samples.append(x)
                    labels.append(m.won)
                    weights.append(2. if max(a[1][0], b[1][0]) <= log(50) else 1.)
                    count += 1
        blocks += int(count > 0)
    if blocks < 3 or len(samples) < 300 or len(set(labels)) < 2:
        return None
    model = LogisticRegression(C=.1, fit_intercept=False, max_iter=150)
    model.fit(samples, labels, sample_weight=weights)
    return model.coef_[0], len(labels), blocks


def roster_forecast(data, history, book, confirmed=(), rosters=(), train_from=date.min, *, players=True):
    """Add an equally weighted roster model, reverting to original odds for missing data."""
    if data.get("completed") or data.get("roster_fit") is not None:
        raise ValueError("Apply roster estimates once to a pre-stage forecast")
    day = date.fromisoformat(data["date"])
    cutoff = date.fromisoformat(data.get("training_cutoff", data["date"]))
    if cutoff > day:
        raise ValueError("Training cutoff cannot follow the stage")
    teams = [team_key(t) for t in data["seeds"]]
    if len(teams) != 16 or len(set(teams)) != 16:
        raise ValueError("Supply 16 distinct teams")
    overrides = {}
    for row in rosters:
        key = team_key(row["team"])
        published = date.fromisoformat(row["published"])
        squad = frozenset(team_key(p) for p in row["players"])
        if (published >= day or key in overrides or not key or len(row["players"]) != 5
                or len(squad) != 5 or "" in squad):
            raise ValueError("Use one dated, pre-stage five per team")
        overrides[key] = (published, squad)

    def fallback(reason):
        return dict(data, roster_fit={"fallback": reason, "pairs": 0})

    if not book.published:
        return fallback("No ranking snapshots")
    rows = [m for m in history_before(history, confirmed, day) if m.day >= train_from]
    features = RosterFeatures(book, players)
    calibration = _calibrate(rows, cutoff, features)
    if calibration is None:
        return fallback("Insufficient ranked validation games")
    beta, n, blocks = calibration
    rating = _fit_ratings(rows, day, features, overrides, {m.key for m in confirmed})
    if rating is None:
        return fallback("Insufficient recent history")
    field = [rating(t) for t in teams]
    covered = sum(r is not None for _, r, _ in field)
    if covered < 2:
        return fallback("No ranked pairs")
    delta = {}
    for fmt in ((3,) if data.get("all_bo3") else (1, 3)):
        mat = np.full((16, 16), np.nan)
        for i, j in combinations(range(16), 2):
            x = _match(field[i], field[j], fmt)
            if x is not None:
                mat[i, j] = expit(np.clip(x @ beta, -12, 12))
                mat[j, i] = 1 - mat[i, j]
        delta["bo" + str(fmt)] = mat
    # Pair-level fallback leaves a missing team's original conditional odds intact
    # even if the simulator selects the roster branch for this tournament.
    models = []
    for model in data["models"]:
        prior = dict(model, weight=model["weight"] / 2)
        adjusted = dict(prior, name="roster_" + model.get("name", "prior"))
        for key, mat in delta.items():
            adjusted[key] = np.where(np.isnan(mat), prior[key], mat).tolist()
        models.extend((prior, adjusted))
    info = dict(pairs=covered * (covered - 1) // 2, validation_games=n, blocks=blocks,
                scored_series=sum(bool(m.round_scores) and (day - m.day).days <= 365 for m in rows),
                player_features=players, ranked_teams=covered)
    return dict(data, models=models, roster_fit=info)
