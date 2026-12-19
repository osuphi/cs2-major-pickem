"""Chronological, regularized team strength estimates for knockout matches."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from pickem.models.map_pool import MapHistory, matchup
from pickem.models.temporal_features import team_key


class KnockoutHistory:
    def __init__(self):
        self.ratings = defaultdict(float)
        self.results = defaultdict(list)
        self.samples = []
        self.maps = MapHistory()
        self.last_day = None

    def features(self, team, day):
        # Elo log-odds, recent residuals, strength of schedule and knockout exposure.
        recent = schedule = count = playoff_count = playoff_residual = 0.0
        for when, residual, opponent, verified in reversed(self.results.get(team, [])):
            age = (day - when).days
            if age > 365:
                break
            weight = 2 ** (-age / 45)
            recent += weight * residual
            schedule += weight * opponent
            count += weight
            if verified and verified < day:
                playoff_count += 2 ** (-age / 120)
                playoff_residual += 2 ** (-age / 120) * residual
        return np.array([self.ratings[team], 4 * recent / (count + 8), schedule / (count + 8),
                         np.log1p(playoff_count), 4 * playoff_residual / (playoff_count + 8)])

    def extend(self, matches):
        """Freeze features within each day, even when several series share a team."""
        for day, group in groupby(matches, key=lambda m: m.day):
            if self.last_day and day <= self.last_day:
                raise ValueError("Process complete days in chronological order")
            games = list(group)
            vectors = {team: self.features(team, day)
                       for m in games for team in (m.first, m.second)}
            for m in games:
                a, b = m.first, m.second
                x = vectors[a] - vectors[b]
                residual = m.won - 1 / (1 + np.exp(-x[0]))
                if m.best_of != 1:
                    self.samples.append((day, m.playoff_known, x, m.won))
                self.results[a].append((day, residual, vectors[b][0], m.playoff_known))
                self.results[b].append((day, -residual, vectors[a][0], m.playoff_known))
                change = (.09 if m.best_of == 1 else .14) * residual
                self.ratings[a] += change
                self.ratings[b] -= change
                self.maps.update(m, 1 / (1 + np.exp(-x[0] / 1.5)))
            self.last_day = day

    def fit(self, day):
        if self.last_day and self.last_day >= day:
            raise ValueError("Use only series completed before the forecast date")
        samples = [row for row in self.samples if (day - row[0]).days <= 730]
        if not samples:
            return None
        dates, known, features, labels = zip(*samples)
        playoff = np.array([bool(d and d < day) for d in known])
        if playoff.sum() < 70:
            return None
        x = np.stack(features)
        # Learn shared coefficients on all BO3/5s and shrink playoff-specific
        # deviations toward zero. No intercept keeps reversed forecasts symmetric.
        design = np.column_stack((x, x * playoff[:, None]))
        penalty = np.repeat([8., 32.], x.shape[1])
        weights = np.array([2 ** (-(day - d).days / 365) for d in dates])
        beta = np.zeros(design.shape[1])
        for _ in range(20):
            p = 1 / (1 + np.exp(-(design @ beta)))
            gradient = design.T @ (weights * (labels - p)) - penalty * beta
            curvature = weights * p * (1 - p)
            hessian = (design.T * curvature) @ design + np.diag(penalty)
            step = np.linalg.solve(hessian, gradient)
            beta += step
            if np.max(np.abs(step)) < 1e-9:
                break
        return beta.reshape(2, -1).sum(axis=0)


def adjusted_matrices(history, day, field, logits, pool, mode):
    """Use a shared map pool and one pre-playoff snapshot for the whole bracket."""
    if history.last_day and history.last_day >= day:
        raise ValueError("Historical data must predate the forecast")
    teams = [team_key(t) for t in field]
    if len(set(teams)) != len(teams):
        raise ValueError("Duplicate team after normalization")
    if mode not in ("maps", "knockout", "combined"):
        raise ValueError("Unknown adjustment")
    use_maps = mode != "knockout"
    if use_maps and (len(pool) != 7 or len(set(pool)) != 7 or not all(pool)):
        raise ValueError("Specify seven distinct active maps")
    beta = history.fit(day) if mode != "maps" else None
    vectors = [history.features(t, day) for t in teams]
    profiles = [history.maps.profile(t, day, pool) for t in teams] if use_maps else []
    bo3 = np.full_like(logits, .5)
    bo5 = np.full_like(logits, .5)
    for i, team in enumerate(teams):
        for j in range(i):
            value = logits[:, i, j]
            if beta is not None:
                support = min(len(history.results.get(t, [])) for t in (team, teams[j]))
                blend = .5 * support / (support + 10)
                estimate = (vectors[i] - vectors[j]) @ beta
                prior = 1 / (1 + np.exp(-value))
                prior = prior**2 * (3 - 2 * prior)
                series = (1 - blend) * prior + blend / (1 + np.exp(-estimate))
                # Analytic inverse of the best-of-three majority polynomial.
                q = .5 + np.sin(np.arcsin(2 * series - 1) / 3)
                value = np.log(q / (1 - q))
            if use_maps:
                short, long = matchup(value, profiles[i], profiles[j])
            else:
                q = 1 / (1 + np.exp(-value))
                short, long = q**2 * (3 - 2 * q), q**3 * (10 - 15 * q + 6 * q**2)
            bo3[:, i, j], bo3[:, j, i] = short, 1 - short
            bo5[:, i, j], bo5[:, j, i] = long, 1 - long
    return bo3, bo5
