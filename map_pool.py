"""Probabilistic seven-map veto and exact series win probabilities."""

from collections import defaultdict
from itertools import combinations, permutations

import numpy as np


class MapHistory:
    def __init__(self):
        self.played = defaultdict(list)
        self.actions = defaultdict(list)

    def observations(self, match):
        return match.maps

    def update(self, match, expected_map):
        for name, won in self.observations(match):
            residual = won - expected_map
            self.played[match.first].append((match.day, name, residual))
            self.played[match.second].append((match.day, name, -residual))
        for team, action, name in match.veto:
            self.actions[team].append((match.day, name, action))

    def profile(self, team, day, pool):
        indices = {m: i for i, m in enumerate(pool)}
        counts, residuals, picks, bans = np.zeros((4, len(pool)))
        for when, name, result in self.played.get(team, []):
            age = (day - when).days
            if 0 < age <= 180 and name in indices:
                weight = 2 ** (-age / 60)
                counts[indices[name]] += weight
                residuals[indices[name]] += weight * result
        for when, name, action in self.actions.get(team, []):
            age = (day - when).days
            if 0 < age <= 180 and name in indices:
                values = picks if action == "pick" else bans
                values[indices[name]] += 2 ** (-age / 45)

        # Separate specialization from overall strength already in the series prior.
        average = residuals.sum() / (counts.sum() + 8)
        delta = 4 * (residuals - average * counts) / (counts + 12)
        frequency = (counts + 1) / (counts.mean() + 1)
        pick = (picks + frequency) * np.exp(delta)
        ban = (bans + 1 / frequency) * np.exp(-delta)
        return delta, pick, ban


# Each row is a possible order of six choices and one remaining map.
ORDERS = np.array(list(permutations(range(7))))
SETS = {k: np.array(list(combinations(range(7), k))) for k in (3, 5)}
SET_ID = {}
for size, groups in SETS.items():
    lookup = {tuple(maps): i for i, maps in enumerate(groups)}
    slots = [2, 3, 6] if size == 3 else [2, 3, 4, 5, 6]
    SET_ID[size] = np.array([lookup[tuple(sorted(row[slots]))] for row in ORDERS])


def veto(first, second):
    """Marginalize both starting sides, first bans, picks and BO3 second bans."""
    _, pick_a, ban_a = first
    _, pick_b, ban_b = second
    first_bans = np.zeros(len(ORDERS))
    all_steps = np.zeros(len(ORDERS))
    for a, b, x, y in ((ban_a, ban_b, pick_a, pick_b), (ban_b, ban_a, pick_b, pick_a)):
        prob = np.full(len(ORDERS), .5)
        for step, weights in enumerate((a, b, x, y, a, b)):
            prob *= weights[ORDERS[:, step]] / weights[ORDERS[:, step:]].sum(axis=1)
            if step == 1:
                # The order of the five surviving maps is immaterial in a BO5.
                first_bans += prob / 120
        all_steps += prob
    return np.bincount(SET_ID[3], all_steps), np.bincount(SET_ID[5], first_bans)


def series_chance(map_chances, weights, size):
    """Probability of winning a majority of the selected maps, for every prior."""
    selected = map_chances[:, SETS[size]]
    tally = np.zeros((*selected.shape[:2], size + 1))
    tally[:, :, 0] = 1
    for i in range(size):
        p = selected[:, :, i, None]
        previous = tally.copy()
        tally *= 1 - p
        tally[:, :, 1:] += previous[:, :, :-1] * p
    return tally[:, :, size // 2 + 1:].sum(axis=2) @ weights


def matchup(logits, first, second):
    delta = first[0] - second[0]
    chances = 1 / (1 + np.exp(-(logits[:, None] + delta)))
    weights3, weights5 = veto(first, second)
    return series_chance(chances, weights3, 3), series_chance(chances, weights5, 5)
