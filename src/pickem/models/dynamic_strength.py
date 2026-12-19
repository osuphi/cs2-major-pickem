"""Chronological team ratings with uncertainty and regularized series calibration."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import groupby
from math import exp, log, sqrt

import numpy as np


@dataclass
class Rating:
    level: float = 0.
    variance: float = 1.
    last: date | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=40))

    def prior(self, day):
        # A longer break increases uncertainty and shrinks stale strength.
        gap = (day - self.last).days if self.last else 0
        decay = 2 ** (-gap / 365)
        return self.level * decay, min(1., self.variance + gap * .0025)

    def features(self, day):
        level, var = self.prior(day)
        resid = count = schedule = maps = map_count = 0.
        for when, surprise, opponent, margin, size in reversed(self.recent):
            age = (day - when).days
            if age > 90:
                break
            weight = 2 ** (-age / 14)
            count += weight
            resid += weight * surprise
            schedule += weight * opponent
            maps += weight * margin
            map_count += weight * size
        return (level, level * sqrt(var), resid / (4 + count), schedule / (4 + count),
                maps / (8 + map_count), log(1 + count))


def update_day(ratings, games, day):
    """A diagonal Gaussian update. No match on a day can affect another's prior."""
    change = defaultdict(float)
    precision = defaultdict(float)
    for m in games:
        a, b = m.first, m.second
        x, vx = ratings[a].prior(day)
        y, vy = ratings[b].prior(day)
        scale = {1: .70, 3: 1., 5: 1.18}[m.best_of]
        scale /= sqrt(1 + .39 * scale ** 2 * (vx + vy))
        p = 1 / (1 + exp(-scale * (x - y)))
        q = 1 / (1 + exp(-.7 * (x - y)))
        margin = sum(w - q for _, w in m.maps)
        for t, direction, opponent in ((a, 1, y), (b, -1, x)):
            surprise = direction * (m.won - p)
            change[t] += scale * surprise
            precision[t] += scale ** 2 * p * (1 - p)
            ratings[t].recent.append((day, surprise, opponent, direction * margin, len(m.maps)))
    for team in change:
        r = ratings[team]
        mu, var = r.prior(day)
        r.variance = 1 / (1 / var + precision[team])
        r.level = mu + r.variance * change[team]
        r.last = day


def _vector(a, b, first, second, fmt):
    gap = [x - y for x, y in zip(a, b)]
    if first and second:
        (rank_a, pts_a), continuity_a, _, _ = first
        (rank_b, pts_b), continuity_b, _, _ = second
        gap += [pts_a - pts_b, rank_b - rank_a, gap[0],
                (1 - continuity_a[0]) * a[0] - (1 - continuity_b[0]) * b[0]]
    else:
        gap += [0.] * 4
    return gap + ([gap[0], gap[6]] if fmt == 1 else [0., 0.])


def _fit(rows, labels, weights):
    # Opposite team order negates every column. Fit with no intercept.
    x = np.asarray(rows)
    w = np.asarray(weights)
    scale = np.maximum(.05, np.sqrt(np.average(x ** 2, weights=w, axis=0)))
    x = x / scale
    coefficients = np.zeros(x.shape[1])
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(x @ coefficients, -35, 35)))
        gradient = x.T @ (w * (labels - p)) - 32 * coefficients
        curvature = (x.T * (w * p * (1 - p))) @ x
        step = np.linalg.solve(curvature + 32 * np.eye(x.shape[1]), gradient)
        coefficients += step
        if abs(step).max() < 1e-8:
            break
    return coefficients / scale


def history_before(history, confirmed, day):
    """Reserve the preceding day unless a match has explicitly been confirmed."""
    def identity(m):
        return m.day, frozenset((m.first, m.second))

    known = {}
    for m in confirmed:
        if m.day >= day or identity(m) in known:
            raise ValueError("Confirmed matches must be unique by date/pair and predate the stage")
        known[identity(m)] = m
    before = day - timedelta(days=1)
    rows = [m for m in history if m.day < before and identity(m) not in known]
    return sorted([*rows, *known.values()], key=lambda m: (m.day, m.key))


def anchor_groups(pairs, dynamic, standard, qualifiers):
    """Match the ensemble's mean cross-group probability for each format."""
    field = {t for m in pairs.values() for t in (m.first, m.second)}
    qualified = set(qualifiers)
    if len(qualifiers) != 8 or len(qualified) != 8 or not qualified <= field or len(field) != 16:
        raise ValueError("Specify eight distinct qualifiers from the 16 seeds")
    result = dynamic.copy()
    for fmt in {m.best_of for m in pairs.values()}:
        cross = [(key, m.first in qualified) for key, m in pairs.items()
                 if m.best_of == fmt and (m.first in qualified) != (m.second in qualified)]
        if len(cross) != 64 or len({frozenset((pairs[k].first, pairs[k].second)) for k, _ in cross}) != 64:
            raise ValueError("Expected all 64 cross-group matchups once per format")
        target = np.mean([standard[k] if first else 1 - standard[k] for k, first in cross])
        p = np.array([dynamic[k] if first else 1 - dynamic[k] for k, first in cross])
        if not (0 < target < 1 and np.all((p > 0) & (p < 1))):
            raise ValueError("Anchoring requires probabilities strictly between zero and one")
        logits = np.log(p / (1 - p))
        lo, hi = -50., 50.
        for _ in range(60):
            mid = (lo + hi) / 2
            q = 1 / (1 + np.exp(-logits - mid))
            if q.mean() < target:
                lo = mid
            else:
                hi = mid
        for (key, first), chance in zip(cross, q):
            result[key] = float(chance if first else 1 - chance)
    return result


def dynamic_forecast(history, pairs, book, confirmed=(), overrides=None, fit_before=None,
                     train_from=date.min):
    """Fit only on past dates. Earlier stages update ratings, never frozen coefficients."""
    day, = {m.day for m in pairs.values()}
    cutoff = fit_before or day
    if cutoff > day:
        raise ValueError("The training cutoff cannot follow the forecast date")
    games = history_before(history, confirmed, day)
    ratings = defaultdict(Rating)
    rows, labels, weights = [], [], []
    for when, group in groupby(games, key=lambda m: m.day):
        group = list(group)
        age = (cutoff - when).days
        if 1 < age <= 730 and when >= train_from:
            teams = {t for m in group for t in (m.first, m.second)}
            features = {t: ratings[t].features(when) for t in teams}
            ranks = {t: book.lookup(t, when, {}) for t in teams}
            for m in group:
                a, b = m.first, m.second
                rows.append(_vector(features[a], features[b], ranks[a], ranks[b], m.best_of))
                labels.append(m.won)
                # Emphasize recent, well-ranked competition without excluding new teams.
                elite = all(ranks[t] and ranks[t][0][0] <= log(50) for t in (a, b))
                weights.append(2 ** (-age / 240) * (3 if elite else 1))
        update_day(ratings, group, when)
    if len(rows) < 100:
        raise ValueError("At least 100 historical series are needed for dynamic calibration")
    beta = _fit(rows, np.array(labels), weights)
    teams = {t for m in pairs.values() for t in (m.first, m.second)}
    features = {t: ratings[t].features(day) for t in teams}
    ranks = {t: book.lookup(t, day, overrides or {}) for t in teams}
    predictions = {}
    for key, m in pairs.items():
        a, b = m.first, m.second
        x = _vector(features[a], features[b], ranks[a], ranks[b], m.best_of)
        predictions[key] = float(1 / (1 + np.exp(-np.clip(x @ beta, -12, 12))))
    return predictions
