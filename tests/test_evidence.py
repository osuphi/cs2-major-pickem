import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pickem_experiments.evidence import RoundHistory, before_stage, map_forecast, opening_market, round_signal
from pickem.swiss.exact_swiss import model_inputs
from pickem.models.temporal_features import Series, read_series
from tests.test_swiss_forecast import fixture


LOCK = "2025-01-02T00:00:00Z"


def quote(**changes):
    row = dict(stage="2025-01-02", first="A", second="I", best_of=1, source="one",
               market="match_moneyline", phase="prematch", decimal_first=1.5, decimal_second=3.,
               captured_at="2025-01-01T22:00:00Z", starts_at="2025-01-02T08:00:00Z")
    return dict(row, **changes)


class EvidenceTests(unittest.TestCase):
    def test_cutoff_and_market_type(self):
        d = fixture()
        for change in [dict(captured_at=LOCK), dict(captured_at="2025-01-02T01:00:00+01:00"),
                       dict(captured_at="2025-01-02T09:10:00Z"), dict(best_of=3), dict(phase="live"),
                       dict(stage="2025-01-03"), dict(market="map_moneyline")]:
            self.assertIs(opening_market(d, [quote(**change)], LOCK), d)
        early = "2025-01-01T20:00:00Z"
        self.assertIs(opening_market(d, [quote()], early), d)
        for lock in ["2025-01-02T00:00:01Z", "2025-01-01T20:00:00"]:
            with self.assertRaises(ValueError):
                opening_market(d, [quote()], lock)

    def test_opening_only_and_reversal(self):
        d = fixture()
        a = opening_market(d, [quote()], LOCK)
        reverse = quote(first="I", second="A", decimal_first=3., decimal_second=1.5)
        self.assertEqual(a, opening_market(d, [reverse], LOCK))
        weights, probs = model_inputs(a)
        self.assertAlmostEqual(weights @ probs[0][:, 0, 8], .5*(weights @ probs[1][:, 0, 8] + 2/3))
        self.assertTrue(np.allclose(probs[0][:, 0, 8] + probs[0][:, 8, 0], 1.))
        self.assertEqual(np.count_nonzero(probs[0] != probs[1]), 4)
        self.assertNotIn("opening", d)
        with self.assertRaises(ValueError):
            opening_market(a, [quote()], LOCK)
        with self.assertRaises(ValueError):
            map_forecast(a, [])

    def test_quotes_latest_per_source_then_median(self):
        q = quote(captured_at="2025-01-01T23:00:00Z", decimal_second=1.5)
        alt = quote(source="two")
        row = opening_market(fixture(), [q, alt, quote()], LOCK)["market_pairs"][0]
        self.assertEqual(row["providers"], 2)
        self.assertAlmostEqual(row["market"], (.5+2/3)/2)
        for bad in [[quote(second="B")], [quote(decimal_first=float("inf"))],
                    [quote(), quote(decimal_first=2.)], [quote(decimal_first=1.)]]:
            with self.assertRaises(ValueError):
                opening_market(fixture(), bad, LOCK)

    def test_confirmation_and_history_fence(self):
        day = date(2025, 1, 2)
        def game(ago, won=1):
            return Series(str(ago), day-timedelta(days=ago), "", "a", "i", 1, won,
                          (("nuke", won),))
        games = [game(2), game(1), game(0), game(-1)]
        self.assertEqual(before_stage(games, [], day), [game(2)])
        self.assertEqual(before_stage(games, [game(1)], day), games[:2])
        with self.assertRaises(ValueError):
            before_stage(games, [game(1, 0)], day)
        with self.assertRaises(ValueError):
            before_stage(games, [game(0)], day)

    def test_margins_and_missing_rounds(self):
        self.assertAlmostEqual(round_signal(13, 5) + round_signal(5, 13), 1.)
        self.assertGreater(round_signal(13, 5), round_signal(13, 11))
        row = dict(id="1", date="2025-01-01", first="a", second="b", best_of=1, won=1,
                   maps=[["nuke", 1]], round_scores=[[13, 8]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games"
            def read(summary):
                path.write_text(json.dumps(dict(row, regulation=summary)), encoding="utf8")
                return read_series(path)[0]
            empty = read({})
            self.assertEqual(RoundHistory(True).observations(empty), RoundHistory().observations(empty))
            rich = read({"nuke": [12, 7, 6, 13]})
            self.assertNotEqual(RoundHistory(True).observations(rich), RoundHistory().observations(rich))
            for bad in [{"nuke": [12, 6, 6, 12]}, {"nuke": [12, 7, 19, 1]}, {"train": [12, 7, 6, 13]}]:
                with self.assertRaises(ValueError):
                    read(bad)
