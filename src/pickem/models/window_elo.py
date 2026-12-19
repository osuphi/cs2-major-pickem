"""Evaluate a Valve-anchored Elo replay with fixed upstream-inspired settings."""

from bisect import bisect_left
from collections import Counter
from datetime import timedelta
from math import exp, log, sqrt

import numpy as np
from scipy.special import expit


def window_forecasts(data, book, prior, preset):
    queries = data["pairs"]
    day = next(iter(queries.values())).day
    # Archive end times are unknown. Only explicitly confirmed previous-stage
    # matches can bypass the one-day embargo used by the other models.
    cutoff = day - timedelta(days=2)
    start = cutoff - timedelta(days=180)
    index = bisect_left(book.published, start) - 1
    entrants = {t for m in queries.values() for t in (m.first, m.second)}
    ratings = {}
    fallback = 1000.0
    table = {}
    if index >= 0:
        table = book.tables[index]
        points = np.array([row[1] for row in table.values()])
        spread = points.std()
        if spread > 0:
            center = points.mean()

            def initial(value):
                return float(np.clip(1000 + 200 * (value - center) / spread, 400, 1600))

            fallback = initial(np.percentile(points, 5))
            for team, row in table.items():
                value = initial(row[1])
                # Use a neutral player rating because the dated HLTV player
                # snapshot required by the original pipeline is unavailable.
                ratings[team] = 0.7 * value + 300 if team in entrants else value

    counts = Counter(dict.fromkeys(table, 15))
    confirmed = data["confirmed_history"]
    played = {(m.day, frozenset((m.first, m.second))) for m in confirmed}
    history = [
        m
        for m in data["history"]
        if start <= m.day <= cutoff
        and (m.day, frozenset((m.first, m.second))) not in played
    ]
    history.extend(m for m in confirmed if start <= m.day < day)
    log_odds = log(10) / 400
    for m in sorted(history, key=lambda m: (m.day, m.key)):
        a, b = m.first, m.second
        ra, rb = ratings.get(a, fallback), ratings.get(b, fallback)
        known_a = counts[a] >= 15 or (counts[a] >= 5 and abs(ra - 1000) > 50)
        known_b = counts[b] >= 15 or (counts[b] >= 5 and abs(rb - 1000) > 50)
        reliability = 0.5 + 0.25 * (int(known_a) + int(known_b))
        weight = {1: 0.8, 3: 1.0, 5: 1.2}[m.best_of]
        age = max(0, (cutoff - m.day).days)
        k = 40 * weight * exp(-age / 50) * reliability
        delta = k * (m.won - expit(log_odds * (ra - rb)))
        ratings[a], ratings[b] = ra + delta, rb - delta
        counts.update((a, b))

    # Integrate independent per-match Gaussian offsets to remove extra
    # Monte Carlo noise before giving the probabilities to our Swiss simulator.
    nodes, weights = np.polynomial.hermite.hermgauss(16)
    scale = {"opening": 0.50, "later": 0.65}[preset]
    elo = {}
    for key, m in queries.items():
        gap = scale * (ratings.get(m.first, fallback) - ratings.get(m.second, fallback))
        noise = {1: 60, 3: 35, 5: 20}[m.best_of]
        elo[key] = float(
            weights @ expit(log_odds * (gap + 2 * noise * nodes)) / sqrt(np.pi)
        )
    blended = {k: (p + prior[k]) / 2 for k, p in elo.items()}
    info = {
        "window_start": start.isoformat(),
        "archive_cutoff": cutoff.isoformat(),
        "vrs_published": book.published[index].isoformat() if table else None,
        "ranked_entrants_at_anchor": len(entrants & table.keys()),
        "replayed_series": len(history),
        "spread_scale": scale,
        "player_rating": "neutral",
    }
    return {"window_elo": elo, "window_elo_vrs_blend": blended}, info
