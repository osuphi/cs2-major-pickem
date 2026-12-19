import unittest

import numpy as np

from pickem.evaluation.decision_audit import _draw, allocations, audit, count_distribution
from pickem.swiss.exact_swiss import sample_outcomes
from tests.test_swiss_forecast import fixture


class TestDecisionAudit(unittest.TestCase):
    def test_distribution_and_validation(self):
        np.testing.assert_allclose(count_distribution([0., .25, 1., .5]), [0., .375, .5, .125, 0.])
        with self.assertRaises(ValueError):
            count_distribution([1.01])

    def test_layouts(self):
        d = fixture()
        card = d["cards"]["test"]
        layouts = allocations(d["seeds"], card)
        self.assertEqual(len(np.unique(layouts, axis=0)), 28)
        self.assertTrue((layouts[0, :2] == 1).all())
        with self.assertRaises(ValueError):
            allocations(d["seeds"], dict(card, **{"3-0": ["A", "A"]}))

    def test_recount_and_path_counts(self):
        for bo3 in (False, True):
            d = fixture(bo3)
            d["opening"] = [.4]*8
            layouts = allocations(d["seeds"], d["cards"]["test"])
            rates, pmf, slots, reach, gradient, first = _draw(d, layouts, 4130, 92)
            roles = sample_outcomes(d, 4130, 92)
            for rate, a in zip(rates[0], layouts):
                hits = ((roles == a) & (a > 0)).sum(axis=1)
                self.assertAlmostEqual(rate, (hits >= 5).mean())
            np.testing.assert_allclose(reach.sum(axis=1), [8, 8, 8, 6, 3])
            self.assertAlmostEqual(slots.sum(), pmf @ np.arange(11))
            self.assertTrue(((rates >= 0) & (rates <= 1)).all())
            self.assertEqual(first.shape, (8,))
            self.assertEqual(gradient.shape, (5, 256))

    def test_shock_against_resimulation(self):
        d = fixture()
        layouts = allocations(d["seeds"], d["cards"]["test"])
        rates = _draw(d, layouts, 20000, 51)[0]
        for index, shift in [(1, .4), (9, -.4)]:
            altered = dict(d, opening=[shift] + [0.]*7)
            roles = sample_outcomes(altered, 20000, 51)
            truth = (((roles == layouts[0]) & (layouts[0] > 0)).sum(axis=1) >= 5).mean()
            self.assertAlmostEqual(truth, rates[index, 0], delta=.008)

    def test_reject_mixed_stages(self):
        d = fixture()
        card = d["cards"]["test"]
        for other in (dict(d, date="2030-01-02"), dict(d, completed=[[]]),
                      dict(d, record_target=[]), fixture(True)):
            with self.assertRaises(ValueError):
                audit([d, other], card, 100)
        result = audit([d], card, 100)
        self.assertEqual(len(result["openings"]), 8)
        self.assertAlmostEqual(sum(result["hits"][5:]), result["pass_rate"])
