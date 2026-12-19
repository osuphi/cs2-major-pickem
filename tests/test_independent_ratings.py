import unittest
from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np

from pickem.evaluation.card_comparison import compare_cards
from pickem.swiss.exact_swiss import model_inputs
from pickem_experiments.independent_ratings import blend_ratings, rating_matrices
from pickem_experiments.seed_effect import SeedObservation, adjust_seeds, fit_seed_effect
from pickem.models.temporal_features import Series
from tests.test_swiss_forecast import fixture


DAY = date(2025, 1, 2)
WIN = Series("1", DAY - timedelta(days=2), "", "a", "b", 1, 1,
             (("nuke", 1),), round_scores=((13, 4),))
OBS = SeedObservation(WIN.day, 1, 9, .5, 1)


class RatingTests(unittest.TestCase):
    def test_all_fits_are_symmetric_and_ordered(self):
        panel = rating_matrices([WIN], ["A", "b", "C"], DAY)
        for fits in panel.values():
            for p in fits.values():
                np.testing.assert_allclose(p + p.T, 1.)
                self.assertGreater(p[0, 2], .5)
                self.assertGreater(p[2, 1], .5)
            self.assertGreater(fits["bo3"][0, 1], fits["bo1"][0, 1])

    def test_embargo_and_confirmed_override(self):
        yesterday = replace(WIN, day=DAY-timedelta(days=1))
        future = replace(WIN, day=DAY+timedelta(days=1))
        for fits in rating_matrices([yesterday, future], "AB", DAY).values():
            np.testing.assert_array_equal(fits["bo3"], .5)
        panel = rating_matrices([WIN], "AB", DAY, [replace(WIN, first="b", second="a")])
        for fits in panel.values():
            self.assertLess(fits["bo3"][0, 1], .5)
        with self.assertRaises(ValueError):
            rating_matrices([], "AB", DAY, [future])

    def test_dynamic_batches_same_day_and_reverts(self):
        other = replace(WIN, key="2", first="b", second="c")
        def rates(games, day=DAY):
            return rating_matrices(games, "ABC", day)["probit"]["bo3"]
        np.testing.assert_allclose(rates([other, WIN]), rates([replace(other, key="0"), WIN]))
        self.assertAlmostEqual(rates([other, WIN])[0, 1], rates([other, WIN])[1, 2])
        self.assertLess(rates([WIN], DAY+timedelta(days=180))[0, 1], rates([WIN])[0, 1])

    def test_margins_and_missing_scores(self):
        def compare(m):
            return rating_matrices([m], "AB", DAY)["rounds"]["bo3"][0, 1]
        self.assertGreater(compare(WIN), compare(replace(WIN, round_scores=((13, 11),))))
        self.assertEqual(compare(replace(WIN, round_scores=())), .5)

    def test_mix_validates_and_preserves_inputs(self):
        for bo3 in (False, True):
            d = fixture(bo3)
            new, _ = blend_ratings([d], [WIN])
            model_inputs(new[0])
            self.assertEqual(d, fixture(bo3))
        with self.assertRaises(ValueError):
            blend_ratings([d, fixture(False)], [])
        with self.assertRaises(ValueError):
            rating_matrices([], ["A", "a"], DAY)


class SeedTests(unittest.TestCase):
    def test_symmetry_and_shrinkage(self):
        b = fit_seed_effect([OBS], DAY)
        self.assertGreater(b, 0.)
        self.assertAlmostEqual(b, fit_seed_effect([replace(OBS, first_seed=9, second_seed=1, won=0)], DAY))
        self.assertEqual(fit_seed_effect([replace(OBS, won=0)], DAY), 0.)
        self.assertEqual(fit_seed_effect([replace(OBS, event_end=DAY-timedelta(days=1))], DAY), 0.)

    def test_entire_event_frozen(self):
        d = dict(fixture(), training_cutoff=DAY.isoformat(), date="2025-01-09")
        early, b = adjust_seeds(d, [OBS, replace(OBS, event_end=DAY)])
        self.assertEqual(b, fit_seed_effect([OBS], DAY))
        self.assertGreater(early["models"][0]["bo3"][0][1], d["models"][0]["bo3"][0][1])
        model_inputs(early)
        self.assertEqual(adjust_seeds(d, [replace(OBS, event_end=DAY)]), (d, 0.))


class CompareTests(unittest.TestCase):
    def test_same_and_reversed_comparison(self):
        d = fixture()
        a = d["cards"]["test"]
        b = {**a, "0-3": ["I", "J"]}
        self.assertFalse(compare_cards([d], a, a, seed=432, draws=200)["switch"])
        x = compare_cards([d], a, b, seed=432, draws=1000)
        y = compare_cards([d], b, a, seed=432, draws=1000)
        self.assertEqual(x["delta"], -y["delta"])
        self.assertEqual(x["standard_error"], y["standard_error"])
        self.assertEqual(x["by_model"][0]["lost"], y["by_model"][0]["gained"])

    def test_threshold_and_disagreement(self):
        d = fixture()
        a = d["cards"]["test"]
        b = {**a, "0-3": ["I", "J"]}
        # Four shared hits. Only the first layout gains the fifth from O.
        roles = np.zeros((100, 16), dtype=int)
        roles[:, :4] = [1, 1, 2, 2]
        roles[:, 14] = 3
        contrary = roles.copy()
        contrary[:, 14] = 0
        contrary[:10, 8] = 3
        with patch("pickem.evaluation.card_comparison.sample_outcomes", side_effect=[roles, roles, contrary]):
            self.assertTrue(compare_cards([d], b, a, seed=1, draws=100)["switch"])
            result = compare_cards([d, d], b, a, seed=1, draws=100)
            self.assertGreater(result["lower"], .005)
            self.assertFalse(result["switch"])
        with self.assertRaises(ValueError):
            compare_cards([dict(d, record_target=[])], b, a, seed=2)
