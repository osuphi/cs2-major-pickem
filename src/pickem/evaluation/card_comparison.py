"""Compare two fixed pre-stage Pick'Em cards on fresh, paired Swiss outcomes."""

import numpy as np

from pickem.evaluation.decision_audit import allocations
from pickem.swiss.exact_swiss import sample_outcomes


def _passes(roles, layout):
    return ((roles == layout) & (layout != 0)).sum(axis=1) >= 5


def compare_cards(forecasts, incumbent, challenger, *, seed, draws=50000, margin=.005):
    """Use a dedicated seed, never one used in card search or selection.

    The lower bound covers Monte Carlo error for this fixed comparison only.
    It does not cover forecast error or a search over many challengers.
    """
    if not forecasts or draws < 2 or not 0 <= margin < 1:
        raise ValueError("Supply forecasts, at least two draws and a margin in [0,1)")
    base = forecasts[0]
    old, new = [allocations(base["seeds"], card)[0] for card in (incumbent, challenger)]
    streams = np.random.SeedSequence(seed).spawn(len(forecasts))
    checks = []
    for data, stream in zip(forecasts, streams):
        if (data.get("completed") or data["seeds"] != base["seeds"]
                or data.get("date") != base.get("date") or "record_target" in data
                or data.get("all_bo3", False) != base.get("all_bo3", False)):
            raise ValueError("Require matching pre-stage, independently sampled forecasts")
        roles = sample_outcomes(data, draws, stream)
        a, b = _passes(roles, old), _passes(roles, new)
        diff = b.astype(float) - a
        checks.append(dict(before=float(a.mean()), after=float(b.mean()),
                           gained=int((b & ~a).sum()), lost=int((a & ~b).sum()),
                           delta=float(diff.mean()), variance=float(diff.var(ddof=1)/draws)))
    gain = sum(c["delta"] for c in checks)/len(checks)
    se = sum(c["variance"] for c in checks)**.5 / len(checks)
    lower = gain - 1.96*se
    return dict(by_model=checks, draws_per_model=draws, margin=margin, delta=gain,
                standard_error=se, lower=lower,
                switch=lower > margin and all(c["delta"] >= 0 for c in checks))
