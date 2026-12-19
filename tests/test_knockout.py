import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pickem.playoffs.knockout import KnockoutHistory
from pickem.models.map_pool import MapHistory, SETS, matchup, veto
from pickem.playoffs.bracket import distribution
from pickem.models.temporal_features import CURRENT_MAPS, Series, read_series
from tests.test_playoffs import fixture


class MapTests(unittest.TestCase):
    def test_neutral_veto_and_bo5(self):
        neutral = (np.zeros(7), np.ones(7), np.ones(7))
        short, long = veto(neutral, neutral)
        np.testing.assert_allclose(short, np.full(35, 1 / 35))
        np.testing.assert_allclose(long, np.full(21, 1 / 21))
        p3, p5 = matchup(np.array([np.log(7 / 3)]), neutral, neutral)
        self.assertAlmostEqual(p3[0], .784)
        self.assertAlmostEqual(p5[0], .83692)

    def test_bans_and_symmetry(self):
        first = (np.linspace(-.6, .6, 7), np.arange(1, 8), np.array([1e9] + [1.] * 6))
        second = (np.zeros(7), np.ones(7), np.ones(7))
        for size, weights in zip((3, 5), veto(first, second)):
            self.assertAlmostEqual(weights.sum(), 1)
            self.assertLess(weights[(SETS[size] == 0).any(axis=1)].sum(), 1e-6)
        for a, b in zip(matchup(np.array([.4]), first, second),
                        matchup(np.array([-.4]), second, first)):
            self.assertAlmostEqual(a[0] + b[0], 1)

    def test_dated_veto_import(self):
        record = dict(id="1", date="2025-05-01", first="A", second="B", best_of=3, won=1,
                      maps=[["Dust II", 1]], veto=[["B", "ban", "de_mirage"]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            path.write_text(json.dumps(record))
            match, = read_series(path)
            self.assertEqual(match.maps, (("dust2", 1),))
            history = MapHistory()
            history.update(match, .5)
            _, _, bans = history.profile("b", date(2025, 5, 2), CURRENT_MAPS)
            self.assertEqual(CURRENT_MAPS[bans.argmax()], "mirage")
            record["veto"] *= 2
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                read_series(path)


class KnockoutTests(unittest.TestCase):
    def test_cold_start_and_cutoff(self):
        data = fixture()
        data.update(date="2025-06-01", map_pool=CURRENT_MAPS)
        history = KnockoutHistory()
        for mode in ("maps", "knockout", "combined"):
            _, mass, _ = distribution(data, history=history, adjust=mode)
            np.testing.assert_allclose(mass, distribution(data)[1])
        with self.assertRaises(ValueError):
            distribution(data, "fixed", history=history, adjust="combined")
        day = date.fromisoformat(data["date"])
        history.extend([Series("x", day, "", "a", "b", 3, 1, ())])
        with self.assertRaises(ValueError):
            distribution(data, history=history, adjust="knockout")

    def test_verified_labels_only_and_symmetry(self):
        start = date(2025, 1, 1)
        verified = date(2025, 4, 1)
        history = KnockoutHistory()
        history.extend([Series(str(i), start + timedelta(days=i), "", "a", "b",
                               3, int(i % 3 != 0), (), verified) for i in range(80)])
        self.assertIsNone(history.fit(verified))
        self.assertEqual(history.features("a", verified)[3], 0)
        tomorrow = verified + timedelta(days=1)
        self.assertTrue(np.isfinite(history.fit(tomorrow)).all())
        data = fixture()
        data["date"] = tomorrow.isoformat()
        _, mass, _ = distribution(data, history=history, adjust="knockout")
        self.assertAlmostEqual(mass.sum(), 1)
        self.assertGreater(mass[:64].sum(), .5)
