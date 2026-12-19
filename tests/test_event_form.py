import unittest
from dataclasses import replace
from datetime import date, timedelta

import numpy as np

from pickem_experiments.event_form import Contest, Evidence, GRID, attach_form, evidence, fit_form, forecast_event
from pickem.swiss.exact_swiss import model_inputs
from tests.test_swiss_forecast import fixture


DAY = date(2025, 1, 2)


class EventFormTests(unittest.TestCase):
    def setUp(self):
        self.opener = Contest("cup", DAY, "a", "b", 3, .25, 1)
        self.next = Contest("cup", DAY + timedelta(days=1), "a", "c", 1, .55, 0)

    def test_marginal_and_sign(self):
        game = [self.opener, self.next]
        for sd in GRID:
            p = forecast_event(game, sd)
            self.assertAlmostEqual(p[0], .25, places=10)
            if sd:
                self.assertGreater(p[1], .55)
        self.assertLess(forecast_event([replace(self.opener, won=0), self.next], .4)[1], .55)
        np.testing.assert_allclose(forecast_event(game, 0), [.25, .55])

    def test_same_day_and_future_never_leak(self):
        later = replace(self.next, day=DAY+timedelta(days=2))
        original = forecast_event([self.opener, self.next], .4)
        reordered = forecast_event([self.next, later, self.opener], .4)
        np.testing.assert_allclose(original, reordered[[2, 0]])
        same = [self.opener, replace(self.next, day=DAY)]
        np.testing.assert_allclose(forecast_event(same, .4), [.25, .55])
        self.assertEqual(evidence(same)[0].observations, 0)

    def test_swap_reverses_probability(self):
        games = [self.opener, self.next]
        opposite = [replace(g, first=g.second, second=g.first, won=1-g.won, p=1-g.p)
                    for g in games]
        np.testing.assert_allclose(forecast_event(games, .6), 1-forecast_event(opposite, .6))

    def test_only_new_pairings_are_scored(self):
        rematch = replace(self.opener, day=DAY+timedelta(days=2))
        e, rows, probs = evidence([self.opener, self.next, rematch])
        self.assertEqual(rows, [1])
        self.assertEqual(e.observations, 1)
        self.assertAlmostEqual(e.losses[0], -np.log(.45))
        self.assertEqual(probs.shape, (len(GRID), 3))

    def test_cutoff_and_penalty(self):
        def sample(i):
            return Evidence(str(i), DAY-timedelta(days=2), 20, (5., 4., 1., 2., 2., 2., 2.))
        events = [sample(i) for i in range(30)]
        self.assertEqual(fit_form(events[:29], DAY), 0.)
        self.assertEqual(fit_form(events, DAY-timedelta(days=1)), 0.)
        self.assertEqual(fit_form(events, DAY), .2)
        with self.assertRaises(ValueError):
            fit_form(events+[events[0]], DAY)
        d = fixture()
        self.assertIs(attach_form(d, []), d)
        altered = attach_form(d, events)
        self.assertEqual(altered["form"]["sd"], .2)
        w, p = model_inputs(d)
        ww, pp = model_inputs(altered)
        for fmt in p:
            np.testing.assert_allclose(np.einsum("i,ijk->jk", w, p[fmt]),
                                       np.einsum("i,ijk->jk", ww, pp[fmt]), atol=1e-10)
        with self.assertRaises(ValueError):
            attach_form(altered, events)
        with self.assertRaises(ValueError):
            attach_form(dict(d, completed=[[]]), events)

    def test_reject_bad_games(self):
        for g in [replace(self.next, event="other"), replace(self.next, p=np.nan),
                  replace(self.next, best_of=5), replace(self.next, first="c")]:
            with self.assertRaises(ValueError):
                evidence([self.opener, g])
