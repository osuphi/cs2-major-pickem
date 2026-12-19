"""Dated roster profiles and antisymmetric style effects on pre-stage BO3 odds."""

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations, groupby
from math import exp, isfinite
from pathlib import Path

import numpy as np
from scipy.special import expit

from pickem.models.dynamic_strength import Rating, _fit, _vector, update_day
from pickem_experiments.evidence import before_stage
from pickem.models.lineup_net import Lineups
from pickem.models.temporal_features import KNOWN_MAPS, read_series, team_key


MAPS = sorted(KNOWN_MAPS)
BLOCKS = ("tactics", "veto_matchup", "roles", "style_matchup")
COLUMNS = (slice(0, 3), slice(3, 5), slice(5, 9), slice(9, 12))


class Profiles:
    """Only snapshots published strictly before the query are visible."""

    def __init__(self, rows, book):
        self.book = book
        self.versions = defaultdict(list)
        self.ambiguous = []
        for table in book.tables:
            counts = Counter(n for _, _, five in table.values() for n in five)
            self.ambiguous.append({n for n, count in counts.items() if count > 1})
        for row in rows:
            name = team_key(row["handle"])
            published = date.fromisoformat(row["published"])
            through = date.fromisoformat(row["through"])
            n = row["maps"]
            if not name or through > published or type(n) is not int or n < 1:
                raise ValueError("Invalid profile date, name or map count")
            if (row.get("job", "") not in ("", "IGL", "AWPer", "Spacetaker", "Lurker", "Flex", "Fill")
                    or row["attack"] not in ("", "AWPer", "Spacetaker", "Lurker", "Half-Lurker")
                    or row["defense"] not in ("", "AWPer", "Anchor", "Mixed", "Rotator")):
                raise ValueError("Unknown role")
            for k in ("oap_t", "oap_ct", "pokt_t", "podt_t", "adnt_rank_t", "adat_rank_t"):
                if not isfinite(row[k]) or not 0 <= row[k] <= (1 if "rank" in k else 100):
                    raise ValueError(f"Invalid profile statistic: {k}")
            self.versions[name].append((published, through, row))
        for versions in self.versions.values():
            versions.sort(key=lambda x: x[0])
            if len(set(v[0] for v in versions)) != len(versions):
                raise ValueError("Duplicate or ambiguous profile for the same publication date")

    def squad(self, team, day, overrides, rank):
        names = overrides.get(team, rank[2] if rank else ())
        if len(names) != 5:
            return None
        index = bisect_left(self.book.published, day) - 1
        shared = self.ambiguous[index] if index >= 0 else set()
        rows = []
        for nick in sorted(names):
            if nick in shared:
                continue
            for published, through, row in reversed(self.versions.get(nick, ())):
                if published >= day:
                    continue
                age = (day-through).days
                if age <= 730 and row["maps"] >= 10 and row["attack"] and row["defense"]:
                    rows.append((row, 2**(-age/365) * row["maps"]/(row["maps"]+10)))
                break
        if len(rows) < 3:
            return None

        def avg(fn):
            return sum(w * fn(r) for r, w in rows) / 5

        # Centre tendencies before shrinkage. Missing players add no deviation.
        igl = avg(lambda r: float(r["job"] == "IGL") - .2 if r.get("job") else 0.)
        awp = avg(lambda r: (r["attack"] == "AWPer") - .2)
        space = avg(lambda r: (r["attack"] == "Spacetaker") - .4)
        anchor = avg(lambda r: (r["defense"] == "Anchor") - .3)
        engage = avg(lambda r: (r["oap_t"] - 20)/10)
        hold = avg(lambda r: (r["oap_ct"] - 20)/10)
        trade = avg(lambda r: (r["podt_t"] + r["pokt_t"] - 40)/20)
        split = avg(lambda r: (r["adnt_rank_t"] + r["adat_rank_t"] - 1.2)/.4)
        lurk = avg(lambda r: {"Lurker": 1., "Half-Lurker": .5}.get(r["attack"], 0.) - .3)
        rotate = avg(lambda r: (r["defense"] == "Rotator") - .4)
        return np.array([igl, awp, space, anchor, engage, hold, trade, split, lurk, rotate])


@dataclass
class Pool:
    pick: np.ndarray
    deny: np.ndarray
    away: np.ndarray
    form: np.ndarray


class Tactics:
    def __init__(self):
        self.logs = defaultdict(lambda: deque(maxlen=150))

    def add(self, match, expected):
        if match.best_of != 3 or len(match.veto) != 6:
            return
        if [x[1] for x in match.veto] != ["ban", "ban", "pick", "pick", "ban", "ban"]:
            return
        if any(k not in MAPS for _, _, k in match.veto):
            return
        played = dict(match.maps)
        a, b = match.first, match.second
        for team, other, sign in ((a, b, 1), (b, a, -1)):
            own = [k for t, action, k in match.veto if t == team and action == "pick"]
            away = [k for t, action, k in match.veto if t == other and action == "pick"]
            ban = [k for t, action, k in match.veto[:2] if t == team and action == "ban"]
            if (len(own) == len(away) == len(ban) == 1
                    and own[0] in played and away[0] in played):
                self.logs[team].append((match.day, MAPS.index(own[0]), MAPS.index(away[0]),
                                        MAPS.index(ban[0]), sign*(played[own[0]]-expected),
                                        sign*(played[away[0]]-expected)))

    def field(self, team, day):
        picks, bans, away, residual = np.zeros((4, len(MAPS)))
        mass = own_sum = 0.
        for when, home, other, ban, win, upset in reversed(self.logs.get(team, ())):
            age = (day-when).days
            if age > 180:
                break
            if age <= 0:
                continue
            weight = 2**(-age/60)
            picks[home] += weight
            bans[ban] += weight
            away[other] += weight
            residual[other] += weight*upset
            mass += weight
            own_sum += weight*win
        if mass < 3:
            return None
        p, b = picks/(mass+5), bans/(mass+5)
        form = np.array([own_sum/(mass+8), residual.sum()/(mass+8), p @ p])
        return Pool(p, b, residual/(away+5), form)


def contrast(a, b, left, right):
    """Each interaction changes sign exactly when the two teams are exchanged."""
    features = np.zeros(12)
    if a is not None and b is not None:
        features[:3] = a.form - b.form
        features[3] = a.deny @ b.pick - b.deny @ a.pick
        features[4] = a.away @ b.pick - b.away @ a.pick
    if left is not None and right is not None:
        features[5:9] = left[:4] - right[:4]
        for k, (i, j) in enumerate(((4, 5), (6, 7), (8, 9)), 9):
            features[k] = left[i]*right[j] - right[i]*left[j]
    return features


class State:
    def __init__(self, profiles):
        self.profiles = profiles
        self.ratings = defaultdict(Rating)
        self.maps = Tactics()

    def team(self, name, day, overrides):
        rank = self.profiles.book.lookup(name, day, overrides)
        return (self.ratings[name].features(day), rank, self.maps.field(name, day),
                self.profiles.squad(name, day, overrides, rank))

    def update(self, games, day):
        for m in games:
            gap = self.ratings[m.first].prior(day)[0] - self.ratings[m.second].prior(day)[0]
            self.maps.add(m, 1/(1+exp(-.7*gap)))
        update_day(self.ratings, games, day)


def samples(history, profiles, allowed):
    """Build all predictors before revealing any of the day's results or bans."""
    state = State(profiles)
    for when, group in groupby(history, key=lambda m: m.day):
        games = list(group)
        eligible = [m for m in games if m.best_of == 3 and m.event in allowed]
        teams = {t: state.team(t, when, {}) for t in {t for m in eligible for t in (m.first, m.second)}}
        for m in eligible:
            a, b = teams[m.first], teams[m.second]
            base = _vector(a[0], b[0], a[1], b[1], 3)
            yield when, m.event, base, contrast(a[2], b[2], a[3], b[3]), m.won
        state.update(games, when)


@dataclass
class Fit:
    base: np.ndarray
    beta: np.ndarray
    support: list


def effects(z, model):
    """Separate bounded log-odds increments from each block."""
    return np.column_stack([np.clip(z[:, s] @ model.beta[s], -.25, .25) for s in COLUMNS])


class Study:
    """Fit nuisance strength first, then shrink each style block toward no effect."""

    def __init__(self, rows):
        days, events, x, z, y = zip(*rows, strict=True)
        self.days = np.array([d.toordinal() for d in days])
        self.events = np.array(events)
        self.x, self.z, self.y = np.array(x), np.array(z), np.array(y)
        self.months = sorted({d.replace(day=1) for d in days})
        self.cache = {}

    def fit(self, cutoff):
        age = cutoff.toordinal() - self.days
        subset = (age >= 2) & (age <= 730)
        if subset.sum() < 300:
            return None
        x, z, y = self.x[subset], self.z[subset], self.y[subset]
        w = 2.**(-age[subset]/365)
        base = _fit(x, y, w)
        offset = x @ base
        support, beta = [], np.zeros(12)
        for s in COLUMNS:
            part = z[:, s]
            use = np.any(part != 0, axis=1)
            support.append(int(use.sum()))
            if support[-1] < 100:
                continue
            scale = np.maximum(1e-4, np.sqrt(np.average(part[use]**2, weights=w[use], axis=0)))
            design = part[use] / scale
            coeff = np.zeros(design.shape[1])
            for _ in range(15):
                pred = expit(offset[use] + design @ coeff)
                grad = design.T @ (w[use] * (y[use] - pred)) - 64*coeff
                h = (design.T * (w[use]*pred*(1-pred))) @ design
                step = np.linalg.solve(h + 64*np.eye(len(coeff)), grad)
                coeff += step
                if abs(step).max() < 1e-8:
                    break
            beta[s] = coeff / scale
        return Fit(base, beta, support)

    def month(self, start):
        if start not in self.cache:
            end = (start.replace(day=28)+timedelta(days=4)).replace(day=1)
            idx = (self.days >= start.toordinal()) & (self.days < end.toordinal())
            fit = self.fit(start)
            if fit is None:
                return None
            self.cache[start] = (idx, self.x[idx] @ fit.base, effects(self.z[idx], fit))
        return self.cache[start]

    def gate(self, cutoff):
        # Only earlier months. A one-unit ridge term stabilizes small probability differences.
        num, den, seen = np.zeros(4), np.ones(4), np.zeros(4)
        for start in self.months:
            if start >= cutoff.replace(day=1):
                break
            fold = self.month(start)
            if fold is None:
                continue
            idx, logits, delta = fold
            keep = self.days[idx] < cutoff.toordinal()-1
            p = expit(logits[keep, None])
            change = expit(logits[keep, None] + delta[keep]) - p
            num += ((self.y[idx][keep, None] - p)*change).sum(axis=0)
            den += (change**2).sum(axis=0)
            seen += (change != 0).sum(axis=0)
        return np.where(seen >= 100, np.clip(num/den, 0, 1), 0.)


def adjustments(data, history, profiles, study, confirmed=(), rosters=()):
    day = date.fromisoformat(data["date"])
    cutoff = date.fromisoformat(data.get("training_cutoff", data["date"]))
    teams = list(map(team_key, data["seeds"]))
    if (cutoff > day or len(teams) != 16 or len(set(teams)) != 16 or "" in teams
            or data.get("completed") or "style_adjustment" in data or "opening" in data
            or "record_target" in data):
        raise ValueError("Supply a fresh pre-stage forecast before market or record adjustments")
    overrides = {}
    for row in rosters:
        t = team_key(row["team"])
        squad = frozenset(map(team_key, row["players"]))
        if (date.fromisoformat(row["published"]) >= day or t not in teams or t in overrides
                or len(squad) != 5 or len(row["players"]) != 5 or "" in squad):
            raise ValueError("Invalid or late roster")
        overrides[t] = squad
    fit = study.fit(cutoff) if study else None
    if fit is None:
        return np.zeros((120, 4)), np.zeros(4), [0]*4
    state = State(profiles)
    for when, group in groupby(before_stage(history, confirmed, day), key=lambda m: m.day):
        state.update(list(group), when)
    features = [state.team(t, day, overrides) for t in teams]
    z = np.array([contrast(a[2], b[2], a[3], b[3]) for a, b in combinations(features, 2)])
    return effects(z, fit), study.gate(cutoff), fit.support


def apply_adjustments(data, delta, gate, support, *, raw=False):
    if "style_adjustment" in data or data.get("completed"):
        raise ValueError("Do not adjust twice or after play begins")
    change = np.clip(delta @ (np.ones(4) if raw else gate), -.25, .25)
    i, j = np.triu_indices(16, 1)
    use = change != 0
    a, b = i[use], j[use]
    models = []
    for model in data["models"]:
        mat = np.array(model["bo3"], dtype=float)
        p = mat[a, b]
        num = p * np.exp(change[use])
        mat[a, b] = num / (1-p+num)
        mat[b, a] = 1 - mat[a, b]
        models.append(dict(model, bo3=mat.tolist()))
    info = dict(blocks=list(BLOCKS), support=support, gate=gate.tolist(), raw=raw,
                changed_pairs=int(use.sum()))
    return dict(data, models=models, style_adjustment=info)


def read_profiles(path, book):
    with path.open(encoding="utf-8-sig") as src:
        return Profiles((json.loads(line) for line in src if line.strip()), book)


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem playstyle", description=__doc__)
    cli.add_argument("input", type=Path)
    for key in ("history", "events", "lineups", "profiles", "stage", "confirmed", "output"):
        cli.add_argument("--"+key, type=Path, required=key in ("history", "events", "output"))
    cli.add_argument("--raw", action="store_true", help="Ablation only. Disable forward validation weights.")
    args = cli.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    stage = json.loads(args.stage.read_text(encoding="utf-8-sig")) if args.stage else data
    if (stage["date"] != data["date"] or stage["seeds"] != data["seeds"]
            or stage.get("training_cutoff", stage["date"]) != data.get("training_cutoff", data["date"])):
        cli.error("Stage and forecast must share seeds and dates")
    book = Lineups(args.lineups, stage.get("ranking_aliases"))
    profiles = read_profiles(args.profiles, book) if args.profiles else Profiles([], book)
    events = json.loads(args.events.read_text(encoding="utf-8-sig"))
    if not isinstance(events, list) or not all(isinstance(e, str) and e.strip() for e in events):
        cli.error("Expected an array of training event names")
    history = read_series(args.history)
    confirmed = read_series(args.confirmed) if args.confirmed else []
    limit = date.fromisoformat(data.get("training_cutoff", data["date"])) - timedelta(days=1)
    rows = list(samples((m for m in history if m.day < limit), profiles, set(events)))
    params = adjustments(data, history, profiles, Study(rows) if rows else None,
                         confirmed, stage.get("rosters", []))
    result = apply_adjustments(data, *params, raw=args.raw)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
