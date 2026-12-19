import json
import tempfile
import unittest
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pickem.models.dynamic_strength import Rating, anchor_groups, dynamic_forecast, history_before, update_day
from pickem.models.lineup_net import Lineups
from pickem.models.temporal_features import Series
from pickem.models.train import forecast


DAY = date(2025, 1, 1)


def game(i, age, a="a", b="b", won=1):
    return Series(str(i), DAY - timedelta(days=age), "", a, b, 3, won, (("nuke", won),))


def archive():
    return [game(i, 130 - i, "abcd"[i % 4], "abcd"[(i + 1) % 4], int(i % 3 > 0))
            for i in range(120)]


class StrengthTests(unittest.TestCase):
    def test_group_means_by_format_with_both_match_directions(self):
        field = "abcdefghijklmnop"
        qualifiers = list(field[::2])
        pairs = {(a, b, k): Series("", DAY, "", a, b, k, 0, ())
                 for a in field for b in field if a < b for k in (1, 3)}
        base = {(a, b, k): (.45 if k == 1 else .3) if a in qualifiers else (.55 if k == 1 else .7)
                for a, b, k in pairs}
        dynamic = {key: .45 + i / 1000 for i, key in enumerate(pairs)}
        adjusted = anchor_groups(pairs, dynamic, base, qualifiers)
        for k, target in ((1, .45), (3, .30)):
            cross = [p if a in qualifiers else 1 - p for (a, b, fmt), p in adjusted.items()
                     if fmt == k and (a in qualifiers) != (b in qualifiers)]
            self.assertAlmostEqual(np.mean(cross), target)
        for key in pairs:
            if (key[0] in qualifiers) == (key[1] in qualifiers):
                self.assertEqual(dynamic[key], adjusted[key])
        for q in ([], qualifiers[:7] + ["unknown"], qualifiers[:7] + [qualifiers[0]]):
            with self.assertRaises(ValueError):
                anchor_groups(pairs, dynamic, base, q)

    def test_rank_aliases_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ranks.json"
            row = dict(published="2024-12-15", as_of="2024-12-12",
                       teams=[["Full A", 10, 1600, list("abcde")], ["B", 300, 500, list("fghij")]])
            path.write_text(json.dumps([row]))
            book = Lineups(path, {"Full A": "a"})
            self.assertEqual(book.lookup("a", DAY, {})[0][1], 4.)
            self.assertIsNone(book.lookup("a", date(2024, 12, 15), {}))
            for mapping in ({"B": "Full A"}, {"Full A": "a", "B": "a"}):
                with self.assertRaisesRegex(ValueError, "collision"):
                    Lineups(path, mapping)
            row["teams"].append(["B", 12, 1200, list("pqrst")])
            path.write_text(json.dumps([row]))
            self.assertIsNone(Lineups(path).lookup("b", DAY, {}))
            row["as_of"] = "2024-12-20"
            path.write_text(json.dumps([row]))
            with self.assertRaises(ValueError):
                Lineups(path)

    def test_confirmed_once_and_no_future(self):
        old, yesterday, today = game(1, 2), game(2, 1), game(3, 0)
        confirmed = game(4, 2, "b", "a", 0)
        self.assertEqual(history_before([today, yesterday, old], [], DAY), [old])
        self.assertEqual(history_before([old, yesterday], [yesterday, confirmed], DAY),
                         [confirmed, yesterday])
        for matches in ([today], [old, confirmed], [game(5, -1)]):
            with self.assertRaises(ValueError):
                history_before([], matches, DAY)

    def test_daily_batch_and_inactivity(self):
        a = defaultdict(Rating)
        b = defaultdict(Rating)
        games = [game(1, 0), game(2, 0, "a", "c")]
        update_day(a, games, DAY)
        update_day(b, games[::-1], DAY)
        self.assertEqual(a["a"].level, b["a"].level)
        self.assertGreater(a["a"].level, 0)
        level, variance = a["a"].prior(DAY + timedelta(days=100))
        self.assertLess(level, a["a"].level)
        self.assertGreater(variance, a["a"].variance)

    def test_forecast_symmetry_and_time_cutoffs(self):
        pairs = {i: game(i, 0, a, b) for i, (a, b) in enumerate([("a", "b"), ("b", "a"), ("x", "y")])}
        def predict(history, **kwargs):
            return dynamic_forecast(history, pairs, Lineups(None), **kwargs)
        p = predict(archive())
        self.assertAlmostEqual(p[0] + p[1], 1)
        self.assertEqual(p[2], .5)
        self.assertEqual(p, predict(archive() + [game(200, -1), game(201, 1), game(202, 0)]))
        self.assertNotEqual(p, predict(archive(), confirmed=[game(201, 1)]))
        with self.assertRaises(ValueError):
            predict(archive(), fit_before=DAY + timedelta(days=1))
        with self.assertRaises(ValueError):
            predict(archive(), fit_before=DAY - timedelta(days=70))

    def test_dynamic_training_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            stage = path / "stage.json"
            history = path / "history.jsonl"
            stage.write_text(json.dumps(dict(date=str(DAY), seeds=list("abcdefghijklmnop"))))
            history.write_text("\n".join(json.dumps(dict(id=m.key, date=str(m.day), first=m.first,
                                                        second=m.second, best_of=m.best_of,
                                                        won=m.won, maps=m.maps)) for m in archive()))
            args = SimpleNamespace(history=history, stage=stage, lineups=None, confirmed=None,
                                   strength="dynamic", train_from=date.min, window_elo=None)
            model, = forecast(args)["models"]
            self.assertEqual(model["weight"], 1.)
            for fmt in ("bo1", "bo3"):
                p = np.array(model[fmt])
                np.testing.assert_allclose(p + p.T, 1)
            args.window_elo = "opening"
            with self.assertRaises(ValueError):
                forecast(args)
