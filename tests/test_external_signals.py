import unittest
from datetime import datetime

import numpy as np

from pickem_experiments.evidence import opening_market
from pickem.swiss.exact_swiss import model_inputs
from pickem_experiments.external_signals import bucket_quote, opinion_forecast, review_ballots
from tests.test_swiss_forecast import fixture


LOCK = "2025-01-02T00:00:00Z"
T = int(datetime.fromisoformat(LOCK).timestamp())


def point(offset, width=300, p=.6):
    return dict(timestamp=T+offset, resolution_seconds=width, price=p)


def lookup(points, **changes):
    spec = dict(stage=LOCK[:10], first="A", second="I", best_of=1, source="test",
                opened="2025-01-01T00:00:00Z", starts_at="2025-01-02T01:00:00Z", lock=LOCK)
    return bucket_quote(points, **dict(spec, **changes))


def ballot(**changes):
    return dict(dict(stage=LOCK[:10], published="2025-01-01", source="archive",
                     author="one", card=fixture()["cards"]["test"]), **changes)


class PriceTests(unittest.TestCase):
    def test_reject_settlement_and_overlapping_intervals(self):
        for p in (point(-300), point(-1), point(100), point(-700, 0, .5),
                  point(-500, 0, 1), point(-500, 300, 1), point(-90000)):
            self.assertIsNone(lookup([p]))

    def test_latest_complete_observation(self):
        q = lookup([point(-450), point(-1000, p=.3), point(-100, p=.99)])
        self.assertEqual(q["bucket_start"], T-450)
        d = opening_market(fixture(), [q], LOCK)
        self.assertAlmostEqual(d["market_pairs"][0]["market"], .6)
        self.assertIsNone(lookup([point(-450)], lock="2025-01-01T23:57:30Z"))

    def test_invalid_markets(self):
        with self.assertRaises(ValueError):
            lookup([point(-900), point(-900, p=.3)])
        with self.assertRaises(ValueError):
            lookup([point(-450)], lock="2025-01-02T00:01:00Z")
        with self.assertRaises(ValueError):
            lookup([point(-450)], starts_at="2025-01-01T20:00:00Z")


class OpinionTests(unittest.TestCase):
    def test_no_eligible_votes_and_seed_separation(self):
        models = [fixture(), fixture()]
        with self.assertRaises(ValueError):
            review_ballots(models, [], LOCK, seed=17, check_seed=17)
        result = review_ballots(models, [ballot(published=LOCK)], LOCK, draws=200)
        self.assertFalse(result["switch"])
        self.assertEqual(result["opinions"], 0)
        self.assertIsNone(result["comparison"])
        self.assertEqual(result["original"], result["card"])

    def test_cutoff_with_offset_and_date_only(self):
        d = fixture()
        for p in [LOCK, "2025-01-02", "2025-01-02T08:00:00+08:00"]:
            self.assertIs(opinion_forecast(d, [ballot(published=p)], LOCK), d)
        self.assertIs(opinion_forecast(d, [ballot()], "2025-01-01T23:59:00Z"), d)
        self.assertIs(opinion_forecast(d, [ballot(stage="2025-01-01")], LOCK), d)
        self.assertIsNot(opinion_forecast(d, [ballot()], LOCK), d)

    def test_votes_and_symmetry(self):
        for bo3 in (False, True):
            d = fixture(bo3)
            out = opinion_forecast(d, [ballot()], LOCK, share=1)
            _, p = model_inputs(out)
            for i, j in [(0, 2), (2, 8), (8, 14)]:
                self.assertAlmostEqual(p[3][0, i, j], .75)
                self.assertAlmostEqual(p[3][0, j, i], .25)
            self.assertAlmostEqual(p[3][0, 0, 1], .5)
            if not bo3:
                self.assertTrue(.5 < p[1][0, 0, 2] < .75)
            self.assertEqual(d, fixture(bo3))
            with self.assertRaises(ValueError):
                opinion_forecast(out, [ballot()], LOCK)

    def test_duplicate_author_invalid_layout(self):
        for bs in ([ballot(), ballot(author=" ONE ")],
                   [ballot(card={"3-0": ["A", "B"], "advances": ["A"]*6, "0-3": ["O", "P"]})]):
            with self.assertRaises(ValueError):
                opinion_forecast(fixture(), bs, LOCK)

    def test_opposite_ballots_cancel(self):
        d = fixture()
        reverse = ballot(author="two", card={"3-0": ["O", "P"], "advances": list("IJKLMN"),
                                              "0-3": ["A", "B"]})
        out = opinion_forecast(d, [ballot(), reverse], LOCK, share=1)
        np.testing.assert_allclose(model_inputs(out)[1][3], .5)
