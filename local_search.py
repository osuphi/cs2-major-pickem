"""Local search on hard five-hit counts, packed one simulation per bit."""

from itertools import combinations

import numpy as np


def bitplanes(draws):
    return [[int.from_bytes(np.packbits(draws[:, i] == role, bitorder="little").tobytes(), "little")
             for i in range(16)] for role in (1, 2, 3)]


def close_scores(hits):
    """Return disjoint masks of simulations with exactly 3, 4, 5 and 6 hits."""
    levels = [0] * 7
    for mask in hits:
        for k in range(6, 0, -1):
            levels[k] |= levels[k - 1] & mask
        levels[0] |= mask
    return tuple(levels[k - 1] ^ levels[k] for k in (3, 4, 5, 6))


def improve(planes, initial_roles=None):
    slots = [[0] * 16, *planes]
    if initial_roles is None:
        roles = np.zeros(16, dtype=np.int8)
        for role, count in ((1, 2), (3, 2), (2, 6)):
            available = [i for i in range(16) if not roles[i]]
            available.sort(key=lambda i: -slots[role][i].bit_count())
            roles[available[:count]] = role
    else:
        roles = initial_roles.copy()
    for _ in range(8):
        hits = [slots[r][i] for i, r in enumerate(roles)]
        three, four, five, six = close_scores(hits)
        best, choice = 0, None
        for a, b in combinations(range(16), 2):
            x, y = roles[a], roles[b]
            if x == y:
                continue
            # Each team can only hit one role. One new and one old hit cancel.
            u, v = slots[y][a], slots[x][b]
            old, new = hits[a] | hits[b], u | v
            gained = (four & new & ~old) | (three & u & v)
            lost = (five & old & ~new) | (six & hits[a] & hits[b])
            delta = gained.bit_count() - lost.bit_count()
            if delta > best:
                best, choice = delta, (a, b)
        if choice is None:
            break
        a, b = choice
        roles[a], roles[b] = roles[b], roles[a]
    return roles


def suggest_card(outcomes, initial_roles=None):
    return improve(bitplanes(outcomes), initial_roles)
