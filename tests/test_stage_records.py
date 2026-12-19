import unittest
from datetime import date, timedelta

import numpy as np

from pickem.swiss.exact_swiss import model_inputs, sample_outcomes
from pickem.models.lineup_net import Lineups
from pickem_experiments.stage_records import Ratings, distribution, fit, forecast, stages, swiss_labels, training_rows
from pickem.swiss.swiss_rules import round_pairings
from pickem.swiss.swiss_sampling import PICKS, RECORDS, SLOTS, frequencies, simulate, tilt
from pickem.models.temporal_features import Series
from tests.test_swiss_forecast import fixture
from pickem.swiss.unbeaten import distribution as exact_unbeaten


DAY = date(2024, 1, 1)


def event():
    ids = range(16)
    rec, hist = [(0, 0)] * 16, [set() for _ in ids]
    games = []
    for k in range(5):
        for a, b, fmt in round_pairings(ids, k, rec, hist, dict(enumerate(ids)), False):
            games.append(Series(str(len(games)), DAY + timedelta(days=k),
                                "swiss", str(a), str(b), fmt, 1, ()))
            rec[a] = rec[a][0]+1, rec[a][1]
            rec[b] = rec[b][0], rec[b][1]+1
            hist[a].add(b)
            hist[b].add(a)
    return games, {str(i): RECORDS.index(f"{a}-{b}") for i, (a, b) in enumerate(rec)}


class RecordTests(unittest.TestCase):
    def test_auxiliary_stages_and_date_fences(self):
        games, labels = event()
        self.assertEqual(swiss_labels(games[::-1]), labels)
        self.assertIsNone(swiss_labels(games[:-1]))
        self.assertIsNone(swiss_labels(games[:-1] + games[:1]))
        self.assertFalse(list(stages(games, set())))
        self.assertFalse(list(stages(games+[games[-1]], {"swiss"})))
        for lag, count in [(5, 0), (6, 1)]:
            rows = list(training_rows(games, Lineups(None), {"swiss"}, DAY+timedelta(days=lag)))
            self.assertEqual(len(rows), count)

    def test_uncertainty_without_mean_penalty(self):
        state = Ratings(Lineups(None))
        state.squads["a"] = set("abcde")
        state.ratings["a"].level = 1.
        state.ratings["a"].variance = .2
        old = state.prior("a", DAY, {"a": set("abcde")})
        new = state.prior("a", DAY, {"a": set("abcdz")})
        self.assertEqual(old[0], new[0])
        self.assertAlmostEqual(new[1], .36)
        self.assertEqual(state.ratings["a"].variance, .2)

    def test_vector_marginals(self):
        d = fixture()
        w, p = model_inputs(d)
        v, q = model_inputs(dict(d, form={"sd": np.linspace(0., .8, 16), "samples": 64}))
        for k in p:
            np.testing.assert_allclose(np.einsum("i,ijk->jk", w, p[k]), np.einsum("i,ijk->jk", v, q[k]))
        for sd in [[0.]*15, [float("nan")]*16, [1.1]*16]:
            with self.assertRaises(ValueError):
                model_inputs(dict(d, form={"sd": sd}))

    def test_fit_ignores_later_labels_and_conserves_slots(self):
        x = np.random.default_rng(12).normal(size=(16, 3))
        y = np.repeat(np.arange(6), SLOTS)
        rows = [("e"+str(i), DAY-timedelta(days=10+i), x, y) for i in range(4)]
        self.assertIsNone(fit(rows[:3], DAY))
        beta = fit(rows, DAY)
        np.testing.assert_allclose(beta, fit(rows + [("late", DAY, x, y[::-1])], DAY))
        p = distribution(x, beta)
        np.testing.assert_allclose(p.sum(axis=0), SLOTS)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(distribution(x[::-1], beta), p[::-1])

    def test_joint_paths_are_preserved(self):
        d = fixture()
        w, p = model_inputs(d)
        rng = np.random.default_rng(31)
        records = simulate(rng.choice(len(w), 500, p=w), p, rng, records=True)
        np.testing.assert_array_equal(PICKS[records], sample_outcomes(d, 500, 31))
        np.testing.assert_allclose(frequencies(records).sum(axis=0), SLOTS)
        q = np.tile(SLOTS/16, (16, 1))
        expected = tilt(records, q)
        self.assertTrue(set(map(tuple, expected)) <= set(map(tuple, records)))
        adjusted = dict(d, record_target=q.tolist())
        np.testing.assert_array_equal(PICKS[expected], sample_outcomes(adjusted, 500, 31))
        with self.assertRaises(ValueError):
            sample_outcomes(dict(adjusted, completed=[[["A", "I"]]]), 100, 1)
        with self.assertRaises(ValueError):
            exact_unbeaten(adjusted)
        with self.assertRaises(ValueError):
            tilt(records, q*2)

    def test_fallback_and_roster_publication(self):
        d = fixture()
        result = forecast(d, [], Lineups(None), [], mode="records")
        self.assertNotIn("record_target", result)
        np.testing.assert_array_equal(sample_outcomes(result, 200, 3), sample_outcomes(d, 200, 3))
        with self.assertRaises(ValueError):
            forecast(d, [], Lineups(None), [], rosters=[
                dict(team="A", published=d["date"], players=list("abcde"))])
