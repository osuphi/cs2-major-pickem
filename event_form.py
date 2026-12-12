"""Estimate persistent team form from dated, out-of-sample tournament forecasts."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import groupby

import numpy as np
from scipy.special import expit, logit


@dataclass(frozen=True)
class Contest:
    event: str
    day: date
    first: str
    second: str
    best_of: int
    p: float
    won: int


# Effects are in BO1 log-odds units. Match swiss_forecast.expand_form.
GRID = (0., .1, .2, .3, .4, .5, .6)


def _conditional(prior, formats, sd):
    """Integrate two team effects. Recenter each matchup at its supplied prior."""
    p = np.array(prior, dtype=float)
    nodes, weight = np.polynomial.hermite.hermgauss(11)
    weight /= weight.sum()
    z = nodes * sd * np.sqrt(2)
    delta = (z[:, None]-z[None, :])[None, :, :] * np.where(
        np.asarray(formats) == 1, 1., 1.5)[:, None, None]
    joint = weight[:, None]*weight[None, :]
    shift = logit(p)[:, None, None]
    for _ in range(16):
        q = expit(shift + delta)
        error = (q*joint).sum(axis=(1, 2)) - p
        if abs(error).max() < 1e-11:
            return weight, q
        slope = (q*(1-q)*joint).sum(axis=(1, 2))
        shift -= (error/slope)[:, None, None]
    raise ArithmeticError("Could not preserve pre-event matchup probabilities")


def forecast_event(games, sd):
    """Return chronological probabilities in input order. Same-day games are sealed.

    The posterior is factorized between opponents after each date. Marginalize
    their pre-day beliefs before pooling a team's likelihoods from that date.
    """
    if not 0 <= sd <= 1 or not games or len({g.event for g in games}) != 1:
        raise ValueError("Expected one nonempty event and a valid deviation")
    if any(not g.event or g.first == g.second or g.best_of not in (1, 3)
           or not 0 < g.p < 1 or g.won not in (0, 1) for g in games):
        raise ValueError("Invalid contest")
    if not sd:
        return np.array([g.p for g in games])
    prior, q = _conditional([g.p for g in games], [g.best_of for g in games], sd)
    beliefs = defaultdict(lambda: prior.copy())
    result = np.empty(len(games))
    ordered = sorted(range(len(games)), key=lambda i: games[i].day)
    for _, indices in groupby(ordered, key=lambda i: games[i].day):
        updates = defaultdict(lambda: np.zeros_like(prior))
        for i in indices:
            m = games[i]
            a, b = beliefs[m.first], beliefs[m.second]
            pa, pb = q[i] @ b, a @ q[i]
            result[i] = a @ pa
            for name, chance in ((m.first, pa), (m.second, pb)):
                likelihood = chance if m.won else 1-chance
                updates[name] += np.log(np.clip(likelihood, 1e-15, 1.))
        for name, log_like in updates.items():
            posterior = beliefs[name]*np.exp(log_like-log_like.max())
            beliefs[name] = posterior/posterior.sum()
    return result


@dataclass(frozen=True)
class Evidence:
    event: str
    through: date
    observations: int
    losses: tuple


def evidence(games):
    """Score only new pairings after at least one side played on a prior day."""
    seen = set()
    prior = set()
    rows = []
    order = sorted(range(len(games)), key=lambda i: games[i].day)
    for _, group in groupby(order, key=lambda i: games[i].day):
        batch = list(group)
        for i in batch:
            g = games[i]
            pair = frozenset((g.first, g.second))
            if prior.intersection(pair) and pair not in seen:
                rows.append(i)
            seen.add(pair)
        for i in batch:
            prior.update((games[i].first, games[i].second))
    probs = np.stack([forecast_event(games, sd) for sd in GRID])
    y = np.array([g.won for g in games])
    likelihood = np.where(y, probs, 1-probs)
    losses = -np.log(np.clip(likelihood[:, rows], 1e-15, 1.)).sum(axis=1)
    return Evidence(games[0].event, max(g.day for g in games), len(rows), tuple(losses)), rows, probs


def fit_form(events, cutoff):
    """Require whole prior events and reserve the preceding date."""
    valid = [ev for ev in events if ev.through < cutoff-timedelta(days=1)]
    if len({ev.event for ev in valid}) != len(valid):
        raise ValueError("Event evidence must be unique")
    if len(valid) < 30 or sum(ev.observations for ev in valid) < 500:
        return 0.
    # Mild half-normal penalty. The zero-effect baseline is a candidate.
    loss = np.sum([ev.losses for ev in valid], axis=0)
    if loss.shape != (len(GRID),) or not np.isfinite(loss).all():
        raise ValueError("Invalid likelihoods")
    return GRID[int(np.argmin(loss + .5*(np.array(GRID)/.4)**2))]


def attach_form(data, events):
    """Freeze the shared scale at the tournament cutoff, before any stage result."""
    if "form" in data or data.get("completed") or "record_target" in data:
        raise ValueError("Use pre-stage probabilities without a prior form correction")
    start = date.fromisoformat(data["date"])
    cutoff = date.fromisoformat(data.get("training_cutoff", data["date"]))
    if cutoff > start:
        raise ValueError("Cutoff after stage start")
    sd = fit_form(events, cutoff)
    if sd == 0:
        return data
    return dict(data, form=dict(sd=sd, samples=256, seed=1729))
