"""Past-map coordination and contact zones, for pre-match research only."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations, permutations
from math import dist, isfinite


def reply_pairs(deaths, players, hz=64):
    """Count opportunities for living teammates and unique five-second replies.

    Each death is (tick, killer, victim). Pass all deaths including suicides.
    Players killed at the same tick cannot answer for each other.
    """
    if hz <= 0 or len(players) != 10 or sorted(Counter(players.values()).values()) != [5, 5]:
        raise ValueError("Invalid roster or tick rate")
    losses = {}
    for tick, _, victim in deaths:
        if victim not in players or victim in losses:
            raise ValueError("Unidentified or repeated death")
        losses[victim] = tick
    opportunities, replies = Counter(), Counter()
    pending = {}
    for tick, killer, victim in sorted(deaths, key=lambda v: v[0]):
        side = players[victim]
        if killer not in players or players[killer] == side:
            continue
        if victim in pending:
            start, lost = pending[victim]
            if (0 < tick - start <= 5 * hz and losses.get(killer, tick+1) > start
                    and losses.get(killer, tick) >= tick and (lost, killer) in opportunities):
                replies[lost, killer] += 1
        pending[killer] = tick, victim
        for name, team in players.items():
            if team == side and (name not in losses or losses[name] > tick):
                opportunities[victim, name] += 1
    return opportunities, replies


def contact_zone(events):
    """Use the T player's area at first enemy damage, whichever side dealt it."""
    if not events:
        return None
    first = min(e[0] for e in events)
    entries = {(t_area, int(attacking_side == "t")) for tick, attacking_side, t_area in events
               if tick == first}
    if len(entries) != 1:
        return None
    zone, t_first = entries.pop()
    return (zone, t_first) if zone else None


def proximity(points):
    """Positions from one side at a fixed pre-contact landmark."""
    if len(points) != 5 or any(len(x) != 3 or not all(map(isfinite, x)) for x in points.values()):
        raise ValueError("Invalid side coordinates")
    return {(p, q): dist(points[p], points[q]) for p, q in combinations(sorted(points), 2)}

@dataclass
class Side:
    players: frozenset
    # Pair keys point from the first casualty to a potential responder.
    trials: Counter = field(default_factory=Counter)
    replies: Counter = field(default_factory=Counter)
    samples: Counter = field(default_factory=Counter)
    separation: Counter = field(default_factory=Counter)
    attacks: Counter = field(default_factory=Counter)
    defended: Counter = field(default_factory=Counter)
    conceded: Counter = field(default_factory=Counter)


@dataclass
class Profile:
    pairs: tuple
    maps: dict


class Ledger:
    """Use only maps at least two days old. No winner or score enters a feature."""

    def __init__(self):
        self.by_team = defaultdict(list)
        self.maps = []
        self.seen = set()

    def add(self, row, ordered):
        uid = row["uid"]
        day = date.fromisoformat(row["day"])
        if uid in self.seen or len(ordered) != 2 or len(set(ordered)) != 2:
            raise ValueError("Duplicate map or invalid teams")
        sides = [Side(frozenset(five)) for five in row["rosters"]]
        owners = {player: s for s in sides for player in s.players}
        if len(owners) != 10 or any(len(s.players) != 5 for s in sides):
            raise ValueError("Invalid lineups")
        for p, q, n, r in row["pairs"]:
            side = owners[p]
            if owners[q] is not side or p == q or not 0 <= r <= n:
                raise ValueError("Invalid pair")
            side.trials[p, q] += n
            side.replies[p, q] += r
        for p, q, n, total in row["spacing"]:
            side = owners[p]
            if owners[q] is not side or p == q or n <= 0 or not isfinite(total) or total < 0:
                raise ValueError("Invalid spacing")
            pair = tuple(sorted((p, q)))
            side.samples[pair] += n
            side.separation[pair] += total
        for i, zone, n, hits in row["zones"]:
            if i not in (0, 1) or not zone or not 0 <= hits <= n:
                raise ValueError("Invalid contact")
            sides[i].attacks[zone] += n
            sides[1-i].defended[zone] += n
            sides[1-i].conceded[zone] += hits
        for name, side in zip(ordered, sides):
            self.by_team[name].append((day, row["map"], side))
        self.maps.append((day, row["map"], sides))
        self.seen.add(uid)

    @staticmethod
    def weight(day, when):
        age = (day - when).days
        return 2 ** (-age/60) if 2 <= age <= 180 else 0.

    def reference(self, day):
        """Historical map frequencies, T contact locations and defender concessions."""
        ref = defaultdict(lambda: Side(frozenset()))
        for when, mp, sides in self.maps:
            w = self.weight(day, when)
            if w:
                for s in sides:
                    for z, n in s.defended.items():
                        ref[mp].defended[z] += w*n
                        ref[mp].conceded[z] += w*s.conceded[z]
        return ref

    def profile(self, name, day, players):
        if len(players) != 5:
            return None
        maps = defaultdict(lambda: Side(frozenset(players)))
        pairs = Side(frozenset(players))
        used = 0
        for when, mp, s in self.by_team.get(name, ()):
            w = self.weight(day, when)
            shared = s.players & frozenset(players)
            if len(shared) < 3 or not w:
                continue
            used += 1
            for pq in permutations(sorted(shared), 2):
                pairs.trials[pq] += w*s.trials[pq]
                pairs.replies[pq] += w*s.replies[pq]
            for pq in combinations(sorted(shared), 2):
                pairs.samples[pq] += w*s.samples[pq]
                pairs.separation[pq] += w*s.separation[pq]
            for attr in ("attacks", "defended", "conceded"):
                dest = getattr(maps[mp], attr)
                for z, n in getattr(s, attr).items():
                    dest[z] += w*n*(len(shared)/5)
        if used < 3:
            return None

        # Compare each pair to the same responder's record with other teammates.
        # Use equal pair weights after shrinkage, so one prolific player cannot dominate.
        trade = synergy = close = 0.
        for p, q in permutations(sorted(players), 2):
            n, r = pairs.trials[p, q], pairs.replies[p, q]
            others = [k for k in players if k != p and k != q]
            m = sum(pairs.trials[k, q] for k in others)
            u = sum(pairs.replies[k, q] for k in others)
            baseline = (u + 40*.06)/(m+40)
            trade += (r-.06*n)/(n+30)
            synergy += (r-n*baseline)/(n+30) * m/(m+40)
        for pq, n in pairs.samples.items():
            close += (n-pairs.separation[pq]/1200)/(n+30)
        return Profile((trade/20, synergy/20, close/10), dict(maps))


def zone_advantage(attack, defense, reference):
    """Excess exposure to the opponent's unusually vulnerable contact locations."""
    total = sum(reference.defended.values())
    n = sum(attack.attacks.values())
    m = sum(defense.defended.values())
    if total < 50 or n < 3 or m < 3:
        return 0.
    result = 0.
    for z, count in reference.defended.items():
        share = count/total
        # The same lane can be naturally favourable for T against every team.
        typical = (reference.conceded[z]+5)/(count+10)
        visit = (attack.attacks[z] - n*share)/(n+20)
        excess = (defense.conceded[z] - defense.defended[z]*typical)/(defense.defended[z]+12)
        result += visit*excess
    return result


def contrast(first, second, reference, map_name=None):
    """Only supply a map name for a map already announced, never for blind Pick'Em."""
    if first is None or second is None:
        return None
    mix = denom = 0.
    for mp, ref in reference.items():
        if map_name is not None and mp != map_name:
            continue
        a, b = first.maps.get(mp), second.maps.get(mp)
        if not a or not b:
            continue
        weight = min(sum(a.attacks.values()), sum(b.attacks.values()))
        denom += weight
        mix += weight*(zone_advantage(a, b, ref)-zone_advantage(b, a, ref))
    return [a-b for a, b in zip(first.pairs, second.pairs)] + [mix/(denom+10)]


def fit_correction(features, log_odds, labels):
    """Small ridge update around a frozen baseline. No learned team or player IDs."""
    import numpy as np
    from scipy.special import expit

    x, z, y = map(lambda a: np.asarray(a, float), (features, log_odds, labels))
    if x.size == 0 and z.size == 0 and y.size == 0:
        return np.zeros(4)
    if (x.shape != (len(z), 4) or z.ndim != 1 or y.shape != z.shape
            or not np.isfinite(x).all() or not np.isfinite([z, y]).all()
            or not set(y) <= {0., 1.}):
        raise ValueError("Invalid training records")
    if len(y) < 150 or len(set(y)) < 2:
        return np.zeros(4)
    scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), [.002, .001, .02, .001])
    x = x / scale
    beta = np.zeros(4)
    for _ in range(20):
        p = expit(z + x @ beta)
        h = (x.T * (p * (1-p))) @ x + 256*np.eye(4)
        step = np.linalg.solve(h, x.T @ (y-p) - 256*beta)
        beta += step
        if np.max(abs(step)) < 1e-9:
            break
    return beta / scale


def correction(features, beta):
    if features is None:
        return 0.
    if len(features) != 4 or len(beta) != 4 or not all(map(isfinite, (*features, *beta))):
        raise ValueError("Expected four finite features and weights")
    return max(-.15, min(.15, sum(x*b for x, b in zip(features, beta))))
