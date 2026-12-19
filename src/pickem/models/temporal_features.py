"""Pregame features built from completed Counter-Strike series and maps."""

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date

import numpy as np


CURRENT_MAPS = ("ancient", "anubis", "cache", "dust2", "inferno", "mirage", "nuke")
KNOWN_MAPS = set(CURRENT_MAPS) | {"overpass", "train", "vertigo"}
def team_key(value):
    return value.strip().casefold()


def map_key(value):
    key = value.lower().strip().removeprefix("de_").replace(" ", "")
    return "dust2" if key == "dustii" else key


@dataclass(frozen=True)
class Series:
    key: str
    day: date
    event: str
    first: str
    second: str
    best_of: int
    won: int
    maps: tuple[tuple[str, int], ...]
    playoff_known: date | None = None
    veto: tuple[tuple[str, str, str], ...] = ()
    round_scores: tuple[tuple[int, int], ...] = ()
    regulation: tuple[tuple[str, int, int, int, int], ...] = ()


def read_series(path):
    matches = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            first, second = (team_key(row[k]) for k in ("first", "second"))
            maps = tuple((map_key(m), w) for m, w in row.get("maps", []))
            veto = tuple((team_key(t), action, map_key(m)) for t, action, m in row.get("veto", []))
            day = date.fromisoformat(row["date"])
            playoff = row.get("playoff", False)
            known = date.fromisoformat(row.get("verified", row["date"])) if playoff else None
            key = "history:" + str(row["id"])
            scores = tuple((a, b) for a, b in row.get("round_scores", []))
            if scores:
                wins = sum(w for _, w in maps)
                target = row["best_of"] // 2 + 1
                if (len(scores) != len(maps) or max(wins, len(maps) - wins) != target or
                        (wins == target) != bool(row["won"]) or maps[-1][1] != row["won"] or
                        any(type(a) is not int or type(b) is not int or min(a, b) < 0 or a == b or
                            (a > b) != bool(w) for (a, b), (_, w) in zip(scores, maps))):
                    raise ValueError(f"Round scores conflict with maps or winner for {row['id']}")
            if (not first or not second or first == second or key in seen or
                    row["best_of"] not in (1, 3, 5) or row["won"] not in (0, 1) or
                    type(playoff) is not bool or (known and known < day) or
                    any(w not in (0, 1) for _, w in maps) or
                    len({m for _, _, m in veto}) != len(veto) or
                    any(t not in (first, second) or a not in ("pick", "ban") or not m
                        for t, a, m in veto)):
                raise ValueError(f"Invalid historical series {row['id']}")
            seen.add(key)
            event = row.get("event", "")
            if not isinstance(event, str):
                raise ValueError("Event identifiers must be strings")
            regulation = tuple((map_key(name), *values) for name, values in row.get("regulation", {}).items())
            if regulation:
                by_map = {name: score for (name, _), score in zip(maps, scores)}
                if len(set(r[0] for r in regulation)) != len(regulation):
                    raise ValueError("Duplicate regulation map")
                for name, x, y, a, b in regulation:
                    if (name not in by_map or any(type(n) != int or n < 0 for n in (x, y, a, b))
                            or not 0 < a+b <= x+y or x+y != min(24, sum(by_map[name])) - 2
                            or x > by_map[name][0] or y > by_map[name][1]):
                        raise ValueError(f"Invalid non-pistol round summary for {key}")
            matches.append(Series(key, day, event.strip(), first, second, row["best_of"], row["won"],
                                  maps, known, veto, scores, regulation))
    return sorted(matches, key=lambda s: (s.day, s.key))


def chance(delta):
    return 1 / (1 + 10 ** (-np.asarray(delta) / 400))


class PregameHistory:
    def __init__(self):
        self.rating = defaultdict(float)
        self.map_rating = defaultdict(float)
        self.map_count = defaultdict(int)
        self.recent = defaultdict(lambda: deque(maxlen=20))
        self.head_to_head = defaultdict(lambda: deque(maxlen=6))

    def team_features(self, team, day):
        form = list(reversed(self.recent[team]))
        residuals = [result - expected for _, result, expected in form]
        ages = [(day - when).days for when, _, _ in form]
        features = [
            self.rating[team] / 400,
            np.log1p(len(form)),
            np.log1p(ages[0] if ages else 90),
        ]
        for window in (4, 10, 20):
            subset = form[:window]
            features.append((sum(item[1] - 0.5 for item in subset)) / (len(subset) + 4))
            features.append(sum(residuals[:window]) / (len(subset) + 4))
        features.extend((residuals + [0.0] * 4)[:4])
        return features

    def vector(self, first, second, day, best_of, map_pool=CURRENT_MAPS):
        own, other = self.team_features(first, day), self.team_features(second, day)
        gap = self.rating[first] - self.rating[second]
        map_gaps = []
        for name in map_pool:
            a, b = (first, name), (second, name)
            delta = self.map_rating[a] - self.map_rating[b]
            count = min(self.map_count[a], self.map_count[b])
            map_gaps.append((gap + delta * count / (count + 8)) / 400)
        h2h = self.head_to_head[tuple(sorted((first, second)))]
        h2h_gap = sum(w - 0.5 for w in h2h) / (len(h2h) + 4)
        if first > second:
            h2h_gap = -h2h_gap
        strengths = sorted(map_gaps)
        context = [int(best_of == 1), int(best_of == 5), np.std(strengths), np.log1p(len(h2h))]
        return own + other + map_gaps + [min(strengths), max(strengths), h2h_gap] + context

    def update(self, series):
        a, b = series.first, series.second
        gap = self.rating[a] - self.rating[b]
        expected = float(chance(gap))
        difference = 24 * (series.won - expected)
        self.rating[a] += difference
        self.rating[b] -= difference
        self.recent[a].append((series.day, series.won, expected))
        self.recent[b].append((series.day, 1 - series.won, 1 - expected))
        self.head_to_head[tuple(sorted((a, b)))].append(
            series.won if a < b else 1 - series.won
        )
        for name, won in series.maps:
            map_a, map_b = (a, name), (b, name)
            map_delta = self.map_rating[map_a] - self.map_rating[map_b]
            difference = 12 * (won - float(chance(gap + map_delta)))
            self.map_rating[map_a] += difference
            self.map_rating[map_b] -= difference
            self.map_count[map_a] += 1
            self.map_count[map_b] += 1


def pregame_samples(series, queries=(), embargo_days=1, map_pool=CURRENT_MAPS):
    """Use history strictly before the match day, with an extra day for unknown end times."""
    series = sorted(series, key=lambda match: (match.day, match.key))
    history = PregameHistory()
    cursor = 0
    vectors = {}
    for match in sorted([*series, *queries], key=lambda match: (match.day, match.key)):
        while cursor < len(series) and (match.day - series[cursor].day).days > embargo_days:
            history.update(series[cursor])
            cursor += 1
        first, second, day, best_of = match.first, match.second, match.day, match.best_of
        vectors[match.key] = (
            history.vector(first, second, day, best_of, map_pool),
            history.vector(second, first, day, best_of, map_pool),
            float(chance(history.rating[first] - history.rating[second])),
        )
    return series, vectors


def stage_form_vectors(history, known_results, queries, map_pool=CURRENT_MAPS):
    """Freeze one pre-match snapshot from historical data plus completed stage matches."""
    first_day = min(match.day for match in queries)
    rating = PregameHistory()
    # The history source has dates only. Explicit stage results are confirmed completed.
    recent_keys = {(match.day, frozenset((match.first, match.second))) for match in known_results}
    for match in history:
        if ((first_day - match.day).days > 1
                and (match.day, frozenset((match.first, match.second))) not in recent_keys):
            rating.update(match)
    for match in known_results:
        rating.update(match)
    return {
        match.key: (
            rating.vector(match.first, match.second, match.day, match.best_of, map_pool),
            rating.vector(match.second, match.first, match.day, match.best_of, map_pool),
            float(chance(rating.rating[match.first] - rating.rating[match.second])),
        )
        for match in queries
    }
