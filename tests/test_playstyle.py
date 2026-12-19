import unittest
from datetime import date, timedelta

import numpy as np

from pickem.models.lineup_net import Lineups
from pickem_experiments.playstyle import (Profiles, Study, Tactics, adjustments, apply_adjustments,
                       contrast, samples)
from pickem.models.temporal_features import Series
from tests.test_swiss_forecast import fixture

DAY = date(2025, 1, 1)
FIVE = {"a": frozenset("abcde")}


def profile(n):
    return dict(handle=n, published="2025-01-01", through="2024-12-31", maps=50, job="IGL",
                attack="Spacetaker", defense="Rotator", oap_t=25, oap_ct=15,
                pokt_t=21, podt_t=24, adnt_rank_t=.55, adat_rank_t=.61)


def game(n, winner=1):
    return Series(str(n), DAY+timedelta(days=n), "league", "a", "b", 3, winner,
                  (("nuke", winner), ("inferno", winner)), veto=(
                      ("a", "ban", "mirage"), ("b", "ban", "dust2"),
                      ("a", "pick", "nuke"), ("b", "pick", "inferno"),
                      ("a", "ban", "anubis"), ("b", "ban", "ancient")))


class StyleTests(unittest.TestCase):
    def test_published_before_cutoff_and_missing(self):
        book = Lineups(None)
        rows = [profile(n) for n in "abc"]
        p = Profiles(rows, book)
        self.assertIsNone(p.squad("a", DAY, FIVE, None))
        self.assertIsNotNone(p.squad("a", DAY+timedelta(days=1), FIVE, None))
        self.assertIsNone(p.squad("a", DAY+timedelta(days=731), FIVE, None))
        incomplete = Profiles(rows[:2]+[dict(rows[2], attack="")], book)
        self.assertIsNone(incomplete.squad("a", DAY+timedelta(days=1), FIVE, None))
        for bad in [rows+rows, [dict(rows[0], through="2025-01-02")],
                    [dict(rows[0], oap_t=np.nan)], [dict(rows[0], defense="bad")]]:
            with self.assertRaises(ValueError):
                Profiles(bad, book)

    def test_zero_imputation_and_reverse(self):
        t = Tactics()
        for n in range(5):
            t.add(game(n), .4)
        a, b = [t.field(s, DAY+timedelta(days=7)) for s in "ab"]
        self.assertIsNotNone(a)
        self.assertIsNone(t.field("a", DAY+timedelta(days=2)))
        x, y = np.random.default_rng(14).normal(size=(2, 10))
        z = contrast(a, b, x, y)
        np.testing.assert_allclose(z, -contrast(b, a, y, x))
        np.testing.assert_allclose(contrast(None, b, None, y), 0)
        np.testing.assert_allclose(contrast(a, b, x, None)[5:], 0)

    def test_no_same_day_peeking(self):
        p = Profiles([], Lineups(None))
        past = [game(i) for i in range(6)]
        q = list(samples(past + [game(6, 0), game(6, 1)], p, {"league"}))
        np.testing.assert_allclose(q[-1][2], q[-2][2])
        np.testing.assert_allclose(q[-1][3], q[-2][3])
        self.assertFalse(list(samples(past, p, {"other"})))

    def test_frozen_weights_and_controlled_data(self):
        rng = np.random.default_rng(35)
        rows = [(DAY+timedelta(days=i//5), "aux", rng.normal(size=12),
                 rng.normal(size=12), i%2) for i in range(1000)]
        cut = DAY+timedelta(days=150)
        early = Study([r for r in rows if r[0] < cut-timedelta(days=1)])
        later = Study(rows)
        np.testing.assert_allclose(early.fit(cut).beta, later.fit(cut).beta)
        np.testing.assert_allclose(early.gate(cut), later.gate(cut))
        self.assertTrue(np.all((later.gate(cut) >= 0) & (later.gate(cut) <= 1)))
        self.assertIsNone(later.fit(DAY+timedelta(days=2)))

    def test_safe_fallback_and_symmetry(self):
        d = fixture()
        profiles = Profiles([], Lineups(None))
        blank = adjustments(d, [], profiles, None)
        self.assertEqual(d["models"], apply_adjustments(d, *blank)["models"])
        with self.assertRaises(ValueError):
            adjustments(d, [], profiles, None, rosters=[
                dict(team="a", published=d["date"], players=list("abcde"))])
        updated = apply_adjustments(d, np.ones((120, 4)), np.ones(4), [500]*4)
        for old, new in zip(d["models"], updated["models"]):
            self.assertEqual(old["bo1"], new["bo1"])
            p = np.array(new["bo3"])
            np.testing.assert_allclose(p+p.T, 1.)
            self.assertGreater(p[0, 1], old["bo3"][0][1])
        with self.assertRaises(ValueError):
            apply_adjustments(updated, *blank)
