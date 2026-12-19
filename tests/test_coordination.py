import unittest
from datetime import date, timedelta

import numpy as np

from pickem_experiments.coordination import (Ledger, Side, contact_zone, contrast, correction,
                          fit_correction, proximity, reply_pairs, zone_advantage)

DAY = date(2026, 1, 1)
A = "abcde"
B = "fghij"
PLAYERS = {p: p in A for p in A+B}


def row(i, age=5, mp="nuke"):
    return dict(uid=str(i), day=(DAY-timedelta(days=age)).isoformat(), map=mp,
                rosters=[list(A), list(B)], pairs=[["a", "b", 6, 1], ["c", "b", 3, 0]],
                spacing=[["a", "b", 10, 4000]],
                zones=[[0, "Ramp", 7, 6], [1, "Lobby", 8, 4]])


class TestCoordination(unittest.TestCase):
    def test_reply_needs_living_teammate(self):
        trials, replies = reply_pairs([(1, "f", "c"), (64, "g", "a"), (384, "b", "g")], PLAYERS)
        self.assertNotIn(("a", "c"), trials)
        self.assertEqual(trials["a", "b"], 1)
        self.assertEqual(replies["a", "b"], 1)

    def test_trade_is_unique(self):
        _, r = reply_pairs([(1, "f", "a"), (64, "f", "c"), (80, "b", "f")], PLAYERS)
        self.assertEqual(r, {("c", "b"): 1})
        for t in [64, 385]:
            self.assertFalse(reply_pairs([(64, "f", "c"), (t, "b", "f")], PLAYERS)[1])

    def test_invalid_roster_and_self_damage(self):
        self.assertFalse(reply_pairs([(1, "c", "c")], PLAYERS)[0])
        with self.assertRaises(ValueError):
            reply_pairs([(1, "c", "a"), (2, "d", "a")], PLAYERS)
        with self.assertRaises(ValueError):
            reply_pairs([], {"one": 1})
        with self.assertRaises(ValueError):
            proximity({k: (1, 2, float("nan")) for k in A})

    def test_ambiguous_contacts(self):
        self.assertIsNone(contact_zone([(1, "t", "Ramp"), (1, "ct", "Ramp")]))
        self.assertIsNone(contact_zone([(1, "t", "")]))
        self.assertEqual(contact_zone([(2, "ct", "Ramp"), (1, "t", "Roof")]), ("Roof", 1))

    def test_bad_map_is_atomic(self):
        ledger = Ledger()
        bad = row(0)
        bad["pairs"][0][3] = 10
        with self.assertRaises(ValueError):
            ledger.add(bad, ("red", "blue"))
        self.assertFalse(ledger.maps)
        ledger.add(row(0), ("red", "blue"))
        with self.assertRaises(ValueError):
            ledger.add(row(0), ("red", "blue"))

    def test_frozen_cutoff_and_changed_five(self):
        ledger = Ledger()
        for i, age in enumerate([-30, 0, 1, 2, 180, 181]):
            ledger.add(row(i, age), ("red", "blue"))
        self.assertIsNone(ledger.profile("red", DAY, A))
        ledger.add(row(6), ("red", "blue"))
        ref = ledger.reference(DAY)
        left = ledger.profile("red", DAY, A)
        right = ledger.profile("blue", DAY, B)
        self.assertIsNone(ledger.profile("red", DAY, "abxyz"))
        self.assertIsNone(contrast(None, right, ref))
        self.assertEqual(contrast(left, left, ref), [0.]*4)
        np.testing.assert_allclose(contrast(left, right, ref), -np.array(contrast(right, left, ref)))
        ledger.add(row(7, -1, "ancient"), ("red", "blue"))
        self.assertEqual(left, ledger.profile("red", DAY, A))
        self.assertNotIn("ancient", ledger.reference(DAY))

    def test_zone_effect_is_map_relative(self):
        ref, attacker, defender = [Side(frozenset()) for _ in range(3)]
        ref.defended.update({"A": 100, "B": 100})
        ref.conceded.update({"A": 50, "B": 50})
        defender.defended.update({"A": 30, "B": 30})
        defender.conceded.update({"A": 24, "B": 6})
        attacker.attacks.update({"A": 20, "B": 20})
        self.assertEqual(zone_advantage(attacker, defender, ref), 0)
        attacker.attacks["A"] += 30
        self.assertGreater(zone_advantage(attacker, defender, ref), 0)

    def test_shrinkage_and_symmetry(self):
        y = np.arange(160) % 2
        x = np.tile((y*2-1)[:, None], (1, 4))
        weights = fit_correction(x, np.zeros(len(y)), y)
        self.assertEqual(correction(None, weights), 0)
        self.assertLessEqual(abs(correction(x[0], weights)), .15)
        self.assertAlmostEqual(correction(x[0], weights), -correction(x[1], weights))
        self.assertFalse(fit_correction(x[:149], np.zeros(149), y[:149]).any())
        self.assertFalse(fit_correction([], [], []).any())
