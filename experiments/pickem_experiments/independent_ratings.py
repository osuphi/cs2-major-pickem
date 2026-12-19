"""Alternative pre-stage team ratings. No roster, market or Major labels required."""

from collections import defaultdict
from datetime import date
from itertools import groupby
from math import exp, pi, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, ndtr

from pickem.models.dynamic_strength import history_before
from pickem.models.temporal_features import team_key


# Relative slope of the series win curve. One map carries less information.
SLOPE = {1: 2/3, 3: 1., 5: 1.25}


def _graph(rows, day, teams, rounds):
    """MAP logistic comparison graph, with fractional evidence for round scores."""
    ids = {t: i for i, t in enumerate(teams)}
    edges = []
    for m in rows:
        age = (day - m.day).days
        if age > 365 or (rounds and not m.round_scores):
            continue
        w = 2 ** (-age / 90)
        if rounds:
            # A map is approximately a majority of 25 rounds, and a BO3
            # a majority of 3 maps. Near even odds their slopes multiply
            # to about six. Discount correlated rounds within each map.
            a, b = map(sum, zip(*m.round_scores))
            slope, y = 1/6, a / (a+b)
            w *= (a+b) / 2
        else:
            slope, y = SLOPE[m.best_of], m.won
        edges.append((ids.setdefault(m.first, len(ids)), ids.setdefault(m.second, len(ids)),
                      slope, y, w))
    if not edges:
        return np.zeros(len(teams))
    i, j, scale, label, weight = np.array(edges).T
    i, j = i.astype(int), j.astype(int)

    def objective(x):
        z = (x[i] - x[j]) * scale
        loss = weight @ (np.logaddexp(0, z) - label * z) + x @ x
        deriv = weight * (expit(z) - label) * scale
        grad = np.bincount(i, deriv, len(x)) - np.bincount(j, deriv, len(x))
        return loss, grad + 2*x

    fit = minimize(objective, np.zeros(len(ids)), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "maxiter": 500})
    if not fit.success:
        raise RuntimeError(f"Comparison graph did not converge: {fit.message}")
    return fit.x[:len(teams)]


def _dynamic(rows, day, teams):
    """Independent Gaussian marginals, probit likelihood, daily moment matching."""
    state = {}

    def prior(team, when):
        mu, var, last = state.get(team, (0., 1., when))
        decay = 2 ** (-(when - last).days / 180)
        return decay*mu, 1 - (1-var)*decay**2

    for when, daily in groupby(rows, lambda m: m.day):
        updates = defaultdict(lambda: np.zeros(2))
        for m in daily:
            win, lose = (m.first, m.second) if m.won else (m.second, m.first)
            a, va = prior(win, when)
            b, vb = prior(lose, when)
            sd = sqrt(va + vb + 1/SLOPE[m.best_of]**2)
            z = (a-b)/sd
            mills = exp(-z*z/2 - log_ndtr(z)) / sqrt(2*pi)
            for team, mean, var, sign in ((win, a, va, 1), (lose, b, vb, -1)):
                post = mean + sign * var * mills / sd
                v = var * (1 - var * mills * (mills + z) / sd**2)
                # Combine likelihood increments only, counting each prior once.
                updates[team] += (post/v - mean/var, 1/v - 1/var)
        for team, (eta, precision) in updates.items():
            mean, var = prior(team, when)
            v = 1 / (1/var + precision)
            state[team] = ((mean/var + eta)*v, v, when)
    return np.array([prior(t, day) for t in teams]).T


def rating_matrices(history, teams, day, confirmed=()):
    """Return three independent fits in seed order. Confirmed rows replace date/pair matches."""
    names = list(map(team_key, teams))
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Team names must be distinct and nonempty after normalization")
    rows = history_before(history, confirmed, day)
    bt = _graph(rows, day, names, False)
    margin = _graph(rows, day, names, True)
    mu, var = _dynamic(rows, day, names)
    result = {k: {} for k in ("bt", "probit", "rounds")}
    for fmt, scale in SLOPE.items():
        key = f"bo{fmt}"
        result["bt"][key] = expit(scale * np.subtract.outer(bt, bt))
        result["rounds"][key] = expit(scale * np.subtract.outer(margin, margin))
        sd = np.sqrt(np.add.outer(var, var) + 1/scale**2)
        result["probit"][key] = ndtr(np.subtract.outer(mu, mu)/sd)
    return result


def blend_ratings(forecasts, history, confirmed=(), share=.25):
    """Mix an equal-weight panel into fresh copies of aligned pre-stage forecasts."""
    if not forecasts or not 0 <= share <= 1:
        raise ValueError("Supply forecasts and a share in [0,1]")
    base = forecasts[0]
    for f in forecasts:
        if (f["seeds"] != base["seeds"] or f["date"] != base["date"] or f.get("completed")
                or f.get("all_bo3", False) != base.get("all_bo3", False)
                or any(k in f for k in ("record_target", "opening", "form"))):
            raise ValueError("Expect aligned pre-stage forecasts without additional adjustments")
    panel = rating_matrices(history, base["seeds"], date.fromisoformat(base["date"]), confirmed)
    keys = ("bo3",) if base.get("all_bo3") else ("bo1", "bo3")
    mix = {key: np.mean([r[key] for r in panel.values()], axis=0) for key in keys}

    def blend(m):
        return {**m, **{k: ((1-share)*np.asarray(m[k]) + share*mix[k]).tolist() for k in keys}}

    return [{**f, "models": [blend(m) for m in f["models"]]} for f in forecasts], panel
