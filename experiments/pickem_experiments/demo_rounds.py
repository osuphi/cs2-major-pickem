"""Historical CS2 demo observations. Keep live observations separate from pre-match inputs."""

from collections import defaultdict
from datetime import timedelta
from math import dist, isfinite
from statistics import mean

import numpy as np
from scipy.special import expit


def engagements(hurts, deaths, freeze, end, hz=64):
    """Events are (tick, attacking side, attacker, victim side, victim).
    Hurts must record positive health damage. Ticks are inclusive.
    """
    if hz <= 0 or end <= freeze:
        raise ValueError("Invalid round clock")

    def valid(events):
        return sorted((e for e in events if freeze <= e[0] <= end
                       and {e[1], e[3]} == {"t", "ct"} and e[2] and e[4]
                       and e[2] != e[4]), key=lambda e: e[0])

    hits, kills = valid(hurts), valid(deaths)
    result = {}
    for tag, rows in (("damage", hits), ("kill", kills)):
        tick = rows[0][0] if rows else None
        sides = {r[1] for r in rows if r[0] == tick}
        result[tag + "_side"] = next(iter(sides)) if len(sides) == 1 else None
        result[tag + "_time"] = (tick - freeze) / hz if rows else None

    # One reply can trade only the most recent teammate lost to that opponent.
    traded = {}
    for j, (tick, side, _, _, victim) in enumerate(kills):
        for i in range(j - 1, -1, -1):
            old, _, killer, lost_side, _ = kills[i]
            if tick - old > 5 * hz:
                break
            if tick > old and side == lost_side and killer == victim and i not in traded:
                traded[i] = (tick - old) / hz
                break
    for s in ("t", "ct"):
        lost = [i for i, e in enumerate(kills) if e[3] == s]
        result[s + "_deaths"] = len(lost)
        result[s + "_trades"] = sum(i in traded for i in lost)
    unique = kills and (len(kills) == 1 or kills[0][0] != kills[1][0])
    result["opening_traded"] = 0 in traded if unique else None
    # A fixed landmark keeps all live predictors on the same information horizon.
    result["five_seconds"] = None
    if unique and kills[0][0] + 5 * hz < end:
        mark = kills[0][0] + 5 * hz
        prior = [r for r in kills if r[0] <= mark]
        result["five_seconds"] = {
            "ct_losses": sum(r[3] == "ct" for r in prior),
            "t_losses": sum(r[3] == "t" for r in prior),
            "first_damage": result["damage_side"] if hits and hits[0][0] <= mark else None,
        }
    result["trade_seconds"] = list(traded.values())
    return result


def shape(frames):
    """A side's complete 5v5 snapshots, ordered by time, player -> (x,y,z,place)."""
    if not frames or len(frames[0]) != 5 or any(f.keys() != frames[0].keys() for f in frames):
        raise ValueError("Expected five consistent players")
    if any(not all(isfinite(x) for x in v[:3]) for f in frames for v in f.values()):
        raise ValueError("Invalid position")
    last = frames[-1]
    routes = {}
    for player in last:
        path = []
        for f in frames:
            place = f[player][3]
            if place and (not path or path[-1] != place):
                path.append(place)
        routes[player] = path
    nn = [min(dist(v[:3], w[:3]) for k, w in last.items() if k != name)
          for name, v in last.items()]
    travel = mean(sum(dist(f[p][:3], g[p][:3]) for f, g in zip(frames, frames[1:]))
                  for p in last)
    return dict(nearest=mean(nn), isolated=max(nn), travel=travel, routes=routes)


def economy_features(map_name, number, t, ct):
    """Only freeze-end totals. Each side supplies equipment, cash, spent."""
    if not 1 <= number <= 24 or len(t) != 3 or len(ct) != 3:
        raise ValueError("Invalid regulation round")
    if any(x < 0 or not isfinite(x) for x in (*t, *ct)):
        raise ValueError("Invalid economy")
    pistol = number in (1, 13)
    maps = ("ancient", "anubis", "dust2", "inferno", "mirage", "nuke", "overpass", "train", "vertigo")
    base = [1., float(pistol)] + [float(map_name == name) for name in maps]
    gap = [(a - b) / 10000 for a, b in zip(t, ct)]
    return base, gap + [abs(gap[0]), min(t[0], ct[0]) / 10000]


def fit_rounds(x, y):
    """Ridge logistic regression with a fixed penalty and no tuning on later events."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 2 or len(x) < 100 or y.shape != (len(x),)
            or not np.isfinite(x).all() or set(y) != {0., 1.}):
        raise ValueError("Insufficient or invalid training data")
    beta = np.zeros(x.shape[1])
    for _ in range(20):
        p = expit(x @ beta)
        h = (x.T * (p * (1 - p))) @ x + 32 * np.eye(len(beta))
        delta = np.linalg.solve(h, x.T @ (y - p) - 32 * beta)
        beta += delta
        if np.max(abs(delta)) < 1e-8:
            break
    return beta


class DemoForm:
    """Past regulation performance relative to freeze-end expectations, in map units."""

    def __init__(self):
        self.by_team = defaultdict(list)
        self.seen = set()

    def add(self, uid, day, first, second, residual):
        if uid in self.seen or first == second or not -1 <= residual <= 1:
            raise ValueError("Duplicate or invalid map")
        self.seen.add(uid)
        self.by_team[first].append((day, residual))
        self.by_team[second].append((day, -residual))

    def estimate(self, team, day):
        prior = [(2 ** (-(day - d).days / 30), r) for d, r in self.by_team.get(team, ())
                 if timedelta(days=2) <= day - d <= timedelta(days=60)]
        if len(prior) < 3:
            return None
        return sum(w * r for w, r in prior) / (8 + sum(w for w, _ in prior))

    def gap(self, first, second, day):
        a, b = self.estimate(first, day), self.estimate(second, day)
        return None if a is None or b is None else a - b


def fit_offset(gaps, logits, outcomes):
    """Learn a single bounded nonnegative slope for a pre-existing BO3 forecast."""
    x, z, y = map(lambda v: np.asarray(v, float), (gaps, logits, outcomes))
    if (len(x) < 100 or x.ndim != 1 or y.shape != x.shape or z.shape != x.shape
            or not np.isfinite([x, z, y]).all() or set(y) != {0., 1.}):
        return 0.
    beta = 0.
    for _ in range(12):
        p = expit(z + x * beta)
        beta += (x @ (y - p) - .25 * beta) / ((x*x) @ (p * (1-p)) + .25)
    return float(np.clip(beta, 0., 4.))


def offset(gap, beta):
    return 0. if gap is None else float(np.clip(gap * beta, -.15, .15))
