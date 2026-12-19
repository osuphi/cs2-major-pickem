import unittest
from datetime import date, timedelta

import numpy as np

from pickem_experiments.demo_rounds import (DemoForm, economy_features, engagements, fit_offset,
                         fit_rounds, offset, shape)


class DemoTests(unittest.TestCase):
    def test_contact_and_clock(self):
        hit = (124, "ct", "b", "t", "a")
        kill = (188, "t", "a", "ct", "b")
        report = engagements([hit, (120, "t", "a", "t", "x")], [
            (59, "ct", "b", "t", "z"), kill, (600, "ct", "c", "t", "a")], 60, 599)
        self.assertEqual((report["damage_side"], report["damage_time"]), ("ct", 1))
        self.assertEqual((report["kill_side"], report["kill_time"]), ("t", 2))
        self.assertEqual(report["ct_trades"], 0)
        self.assertIsNone(engagements([], [], 1, 20)["opening_traded"])

    def test_same_tick_and_trade_boundaries(self):
        kill = (64, "t", "a", "ct", "b")
        for tick, expected in [(64, None), (384, True), (385, False)]:
            reply = (tick, "ct", "c", "t", "a")
            r = engagements([], [kill, reply], 0, 500)
            self.assertIs(r["opening_traded"], expected)
        self.assertIsNone(engagements([], [kill], 0, 384)["five_seconds"])

    def test_single_reply_and_no_future_kills(self):
        events = [(64, "t", "a", "ct", "b"), (80, "t", "a", "ct", "c"),
                  (90, "ct", "d", "t", "a"), (390, "t", "e", "ct", "d")]
        r = engagements([], events, 0, 500)
        self.assertFalse(r["opening_traded"])
        self.assertEqual(r["ct_trades"], 1)
        self.assertEqual(r["five_seconds"]["ct_losses"], 2)
        self.assertEqual(r["five_seconds"], engagements([], events[:3], 0, 500)["five_seconds"])

    def test_position_and_missing_player(self):
        f = {k: (0, 0, k, "A") for k in range(5)}
        g = {k: (3, 4, k, "B") for k in f}
        report = shape([f, f, g])
        self.assertEqual(report["routes"][0], ["A", "B"])
        self.assertEqual(report["nearest"], 1.)
        self.assertEqual(report["travel"], 5.)
        del g[1]
        with self.assertRaises(ValueError):
            shape([f, g])

    def test_regulation_freeze(self):
        a, b = economy_features("nuke", 13, [4000, 500, 3000], [3000, 300, 2000])
        self.assertEqual(a[1], 1)
        self.assertAlmostEqual(b[0], .1)
        with self.assertRaises(ValueError):
            economy_features("nuke", 25, [0]*3, [0]*3)
        with self.assertRaises(ValueError):
            economy_features("nuke", 1, [float("nan")]*3, [0]*3)

    def test_form_rejects_duplicates_and_future(self):
        form = DemoForm()
        d = date(2026, 6, 1)
        for k in [-61, -4, -3, -1, 0, 1]:
            form.add(str(k), d + timedelta(days=k), "a", "b", -.1)
        self.assertIsNone(form.gap("a", "b", d))
        form.add("extra", d - timedelta(days=2), "a", "b", -.1)
        self.assertLess(form.gap("a", "b", d), 0)
        self.assertEqual(form.gap("a", "b", d), -form.gap("b", "a", d))
        self.assertIsNone(form.gap("a", "c", d))
        with self.assertRaises(ValueError):
            form.add("extra", d, "a", "b", 1)

    def test_shrinkage_and_abstention(self):
        y = np.arange(120) % 2
        x = (2*y - 1)*.05
        self.assertGreater(fit_rounds(x[:, None], y)[0], 0)
        self.assertEqual(fit_offset(-x, np.zeros(120), y), 0)
        self.assertGreater(fit_offset(x, np.zeros(120), y), 0)
        self.assertEqual(fit_offset(x[:50], np.zeros(50), y[:50]), 0)
        self.assertEqual(offset(None, 2.), 0.)
        self.assertEqual(offset(.5, 4.), .15)
