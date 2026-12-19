"""Estimate a single residual seed effect from completed earlier events."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from pickem.swiss.exact_swiss import model_inputs


@dataclass(frozen=True)
class SeedObservation:
    event_end: date
    first_seed: int
    second_seed: int
    probability: float
    won: int


def fit_seed_effect(observations, cutoff):
    """Fit a log-odds increment per 8 places, with N(0, 0.5²) shrinkage."""
    eligible = [r for r in observations if r.event_end < cutoff - timedelta(days=1)]
    if not eligible:
        return 0.
    for r in eligible:
        if (not 1 <= r.first_seed <= 16 or not 1 <= r.second_seed <= 16
                or r.first_seed == r.second_seed or r.won not in (0, 1)
                or not 0 < r.probability < 1):
            raise ValueError("Invalid seed observation")
    x = np.array([(r.second_seed-r.first_seed)/8 for r in eligible])
    z = logit([r.probability for r in eligible])
    y = np.array([r.won for r in eligible])

    def score(beta):
        return x @ (expit(z + beta*x) - y) + 4*beta

    # Only allow additional weight on the higher seed. The ridge term
    # guarantees a positive derivative of the loss at this upper bracket.
    return 0. if score(0.) >= 0 else brentq(score, 0., 1 + abs(x).sum()/4)


def adjust_seeds(data, observations):
    """Use the event start as the cutoff even for its later Swiss stages."""
    cutoff = date.fromisoformat(data["training_cutoff"])
    if (cutoff > date.fromisoformat(data["date"]) or data.get("completed")
            or any(k in data for k in ("form", "record_target", "opening"))):
        raise ValueError("Require unadjusted pre-stage inputs and a valid event cutoff")
    _, matrices = model_inputs(data)
    beta = fit_seed_effect(observations, cutoff)
    if not beta:
        return data, beta
    gap = -np.subtract.outer(np.arange(16), np.arange(16))/8
    models = [dict(m) for m in data["models"]]
    for fmt, values in matrices.items():
        for m, p in zip(models, values):
            adjusted = expit(logit(p) + beta*gap)
            np.fill_diagonal(adjusted, .5)
            m[f"bo{fmt}"] = adjusted.tolist()
    return {**data, "models": models}, beta
