"""Batch pre-stage simulation with the same pairing and draw order as round_pairings."""

import numpy as np

from pickem.swiss.swiss_rules import PAIRING_PRIORITY


def _orders(group):
    if not group:
        yield ()
        return
    for k in range(len(group) - 1, 0, -1):
        for rest in _orders(group[1:k] + group[k + 1:]):
            yield ((group[0], group[k]), *rest)


ORDERS = {n: np.array(list(_orders(tuple(range(n))))) for n in (4, 8)}
ORDERS[6] = np.array(PAIRING_PRIORITY)


def _pairs(group, played):
    n, size = group.shape
    pending = np.arange(n)
    options = ORDERS[size]
    pairs = group[:, options[0]]
    for order in options:
        attempt = group[pending][:, order]
        a, b = attempt.transpose(2, 0, 1)
        clash = (played[pending[:, None], a] & (1 << b)).any(axis=1)
        pairs[pending[~clash]] = attempt[~clash]
        pending = pending[clash]
        if not len(pending):
            break
    if size != 6 and len(pending):
        raise ValueError("No rematch-free pairing")
    return pairs


def _batch(models, probabilities, random, records=False, *, observe=None):
    n = len(models)
    rows = np.arange(n)[:, None]
    wins = np.zeros((n, 16), dtype=np.int32)
    losses = np.zeros_like(wins)
    played = np.zeros_like(wins)
    opponents = []
    seeds = np.arange(16)
    bo3 = probabilities[3]
    bo1 = probabilities.get(1, bo3)
    offset = 0
    for k, sizes in enumerate(((16,), (8, 8), (4, 8, 4), (6, 6), (6,))):
        if k == 0:
            pair = np.broadcast_to(seeds.reshape(2, 8).T, (n, 8, 2))
            chance = probabilities.get(0, bo1)[models[:, None], pair[:, :, 0], pair[:, :, 1]]
        else:
            diff = wins - losses
            buchholz = sum(diff[rows, opp] for opp in opponents)
            key = losses * 512 - buchholz * 16 + seeds
            key[(wins == 3) | (losses == 3)] = 4096
            ranked = key.argsort(axis=1)[:, :sum(sizes)]
            groups = np.split(ranked, np.cumsum(sizes)[:-1], axis=1)
            # Scalar code visits record groups in the order of their first seed.
            first = np.column_stack([g.min(axis=1) for g in groups])
            order = np.concatenate([np.broadcast_to(first[:, i:i+1], (n, size // 2))
                                    for i, size in enumerate(sizes)], axis=1)
            pair = np.concatenate([_pairs(g, played) for g in groups], axis=1)
            pair = pair[rows, order.argsort(axis=1, kind="stable")]
            a, b = pair.transpose(2, 0, 1)
            deciding = (wins[rows, a] == 2) | (losses[rows, a] == 2)
            chance = np.where(deciding, bo3[models[:, None], a, b], bo1[models[:, None], a, b])
        a, b = pair.transpose(2, 0, 1)
        end = offset + a.shape[1]
        won = random[:, offset:end] < chance
        if observe is not None:
            observe(k, a, b, won, chance)
        offset = end
        wins[rows, np.where(won, a, b)] += 1
        losses[rows, np.where(won, b, a)] += 1
        if k < 4:
            opp = np.zeros_like(wins)
            opp[rows, a], opp[rows, b] = b, a
            opponents.append(opp)
            played[rows, a] |= 1 << b
            played[rows, b] |= 1 << a
    if records:
        return np.where(wins == 3, 5 - losses, wins).astype(np.int8)
    return np.where(wins == 3, np.where(losses == 0, 1, 2),
                    np.where((wins == 0) & (losses == 3), 3, 0)).astype(np.int8)


def simulate(models, probabilities, rng, *, records=False):
    roles = np.empty((len(models), 16), dtype=np.int8)
    for start in range(0, len(models), 4096):
        batch = models[start:start + 4096]
        roles[start:start + len(batch)] = _batch(batch, probabilities, rng.random((len(batch), 33)), records)
    return roles


RECORDS = ("0-3", "1-3", "2-3", "3-2", "3-1", "3-0")
SLOTS = np.array([2, 3, 3, 3, 3, 2])
PICKS = np.array([3, 0, 0, 2, 2, 1], dtype=np.int8)


def frequencies(records):
    return np.array([(records == i).mean(axis=0) for i in range(6)]).T


def tilt(records, target):
    """Resample intact Swiss runs, with a tempered, bounded change of measure."""
    q = np.asarray(target, dtype=float)
    if (q.shape != (16, 6) or not np.all(np.isfinite(q) & (q > 0))
            or not np.allclose(q.sum(axis=1), 1) or not np.allclose(q.sum(axis=0), SLOTS)):
        raise ValueError("Invalid six-record probabilities or Swiss totals")
    # Team records are correlated. Shrink their joint log-ratio and cap each run's weight.
    log_ratio = np.log(q / np.maximum(frequencies(records), 1/len(records)))
    change = log_ratio[np.arange(16), records].sum(axis=1) / 4
    cdf = np.exp(np.clip(change, -np.log(3), np.log(3))).cumsum()
    grid = (np.arange(len(records)) + .5) * (cdf[-1] / len(records))
    return records[np.searchsorted(cdf, grid)]
