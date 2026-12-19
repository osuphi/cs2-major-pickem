import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pickem.models.lineup_net import Lineups
from pickem.models.player_stats import (Players, Sample, build_samples, correction_weight, elite_forecast,
                          fit, predict, read_stats)
from pickem.models.temporal_features import Series


DAY = date(2025, 1, 1)


def series(index, offset=0):
    return Series(f"history:{index}", DAY+timedelta(days=offset), "", "a", "b", 1, 1, (("nuke", 1),))


def box(index, offset=0):
    def five(prefix, k, d):
        return [[prefix+str(i), prefix+str(i), k, d, 5, 80., 75.] for i in range(5)]
    return {"id": index, "date": (DAY+timedelta(days=offset)).isoformat(), "first": "b",
            "second": "a", "best_of": 1, "won": 0, "maps": [
                {"map": "nuke", "score": [8, 13], "teams": [five("b", 10, 15), five("a", 15, 10)]}
            ]}


class PlayerTests(unittest.TestCase):
    def load(self, *rows):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "boxes.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            return read_stats(path, [series(1)])

    def test_reversed_join_and_conflicts(self):
        row = box(1)
        self.assertEqual(self.load(row), {"history:1": row})
        for bad in [dict(row, won=1), dict(row, id=2), box(1, 1), dict(row, maps=[]),
                    dict(row, maps=row["maps"]*2)]:
            with self.assertRaises(ValueError):
                self.load(bad)
        with self.assertRaises(ValueError):
            self.load(row, row)

    def test_invalid_player(self):
        for index, value in [(0, "b1"), (1, ""), (2, -2), (3, 22), (5, float("nan")), (6, 101)]:
            row = box(1)
            row["maps"][0]["teams"][0][0][index] = value
            with self.assertRaises(ValueError):
                self.load(row)

    def test_pregame_and_same_day(self):
        history = [series(1), series(2), series(3, 1)]
        boxes = {m.key: box(i, int(i == 3)) for i, m in enumerate(history, 1)}
        rows, _, _ = build_samples(history, boxes, Lineups(None))
        self.assertIsNone(rows[0].players)
        self.assertIsNone(rows[1].players)
        self.assertEqual(rows[0].team, rows[1].team)
        self.assertGreater(rows[2].players[0], 0)
        boxes[history[-1].key]["maps"][0]["teams"][1][0][2] = 0
        after, _, _ = build_samples(history, boxes, Lineups(None))
        np.testing.assert_array_equal(after[2].players, rows[2].players)

    def test_transfer_ambiguous_handles_and_expiry(self):
        ps = Players(Lineups(None))
        for i in range(2):
            ps.record(DAY, box(i), {"a": 0., "b": 0.})
        next_day = DAY+timedelta(days=1)
        names = {"a0", "a1", "a2", "new1", "new2"}
        self.assertIsNotNone(ps.features("new", next_day, names))
        self.assertIsNone(ps.features("new", DAY+timedelta(days=245), names))
        ps.ids["a2"].add("different")
        self.assertIsNone(ps.features("new", next_day, names))

    def test_frozen_fit_and_reverse_order(self):
        rows = [Sample(DAY+timedelta(days=i), [i%3-1.], np.ones(7)*(i%2-.5), i%2)
                for i in range(260)]
        cutoff = DAY+timedelta(days=205)
        models = fit(rows, cutoff)
        for m, n in zip(models, fit(rows[:204], cutoff)):
            np.testing.assert_allclose(m, n)
        self.assertEqual(correction_weight(rows, cutoff), correction_weight(rows[:204], cutoff))
        self.assertGreater(correction_weight(rows, cutoff), 0.)
        a = predict(models, [1.], np.ones(7))
        b = predict(models, [-1.], -np.ones(7))
        np.testing.assert_allclose(np.add(a, b), 1.)
        self.assertNotEqual(a[0], a[1])
        self.assertEqual(predict(models, [1.], None), (a[0], a[0]))

    def test_fallback(self):
        data = dict(date=DAY.isoformat(), training_cutoff=DAY.isoformat())
        self.assertEqual(0, correction_weight([], DAY))
        self.assertIs(data, elite_forecast(data, [], {}, Lineups(None), [], {}))

    def test_forecast_excludes_future_and_preserves_symmetry(self):
        from dataclasses import replace

        games, boxes = [], {}
        for i in range(175):
            g = series(i, i)
            row = box(i, i)
            if i % 3 == 0:
                g = replace(g, won=0, maps=(("nuke", 0),))
                row["won"] = 1
                row["maps"][0]["score"].reverse()
            games.append(g)
            boxes[g.key] = row
        day = (DAY+timedelta(days=160)).isoformat()

        def run(history):
            forecast = dict(date=day, training_cutoff=day, all_bo3=True, seeds=["a", "b"],
                            models=[{"bo3": [[.5, .5], [.5, .5]]}])
            result = elite_forecast(forecast, history, boxes, Lineups(None), [], {})
            return result["models"][0]["bo3"]

        matrix = run(games)
        self.assertEqual(matrix, run(games[:159]))
        self.assertNotEqual(matrix[0][1], .5)
        self.assertAlmostEqual(matrix[0][1]+matrix[1][0], 1.)
