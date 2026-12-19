import unittest
from unittest.mock import patch

import numpy as np

from pickem.evaluation.card_stability import _paired, audit
from tests.test_swiss_forecast import fixture


class StabilityTests(unittest.TestCase):
    def test_paired_error_and_each_model_floor(self):
        # 20 rescues and 10 losses in the first model. The second model loses one.
        rows = np.array([[50, 60, 20, 10], [40, 39, 2, 3]])
        result = _paired(rows, 100, 0)
        self.assertEqual((result["gained"], result["lost"]), (22, 13))
        self.assertAlmostEqual(result["delta"], .045)
        variances = [np.var([1]*g + [-1]*l + [0]*(100-g-l), ddof=1) / 100
                     for g, l in ((20, 10), (2, 3))]
        self.assertAlmostEqual(result["standard_error"], sum(variances)**.5 / 2)
        strong = np.array([[10, 90, 80, 0], [40, 39, 2, 3]])
        self.assertGreater(_paired(strong, 100, .005)["lower"], .005)
        self.assertFalse(_paired(strong, 100, .005)["switch"])
        strong[1] = [40, 40, 0, 0]
        self.assertTrue(_paired(strong, 100, .005)["switch"])

    def test_only_the_first_card_is_the_incumbent(self):
        d = fixture()
        first = d["cards"]["test"]
        other = {"3-0": first["0-3"], "advances": first["advances"], "0-3": first["3-0"]}
        reordered = {k: list(reversed(v)) for k, v in first.items()}
        args = dict(discovery=100, per_block=100, blocks=2, validation=137, seed=123)
        result = audit([d, d], [first, other, reordered], **args)
        self.assertEqual(result["distinct_anchors"], 2)
        self.assertEqual(result["anchors"][0], result["anchors"][2])
        self.assertEqual(result["block_agreement"], result["block_winners"].count(result["winner"]))
        self.assertGreaterEqual(result["expanded_size"], result["original_size"])
        self.assertLessEqual(result["selection_max_regret"], result["restricted"]["selection_max_regret"])
        check = result["anchors"][0]["paired_vs_winner"]
        self.assertEqual(result["selected"], result["winner"] if check["switch"] else first)
        self.assertAlmostEqual(check["delta"], (check["gained"] - check["lost"]) / (2 * 137))
        self.assertAlmostEqual(check["after"] - check["before"], check["delta"])

    def test_validation_cannot_change_the_search(self):
        d = fixture(True)
        args = dict(discovery=100, per_block=120, blocks=2, seed=87)
        samples = [audit([d, d], [d["cards"]["test"]], validation=n, **args) for n in (101, 203)]
        for k in ("winner", "block_winners", "selection_by_model", "regret_gap"):
            self.assertEqual(samples[0][k], samples[1][k])

    def test_reject_invalid_inputs_before_sampling(self):
        d = fixture()
        card = d["cards"]["test"]
        with patch("pickem.evaluation.card_stability.sample_outcomes") as sample:
            for change in (dict(completed=[[["A", "I"]]]), dict(training_cutoff="2026-01-02"),
                           dict(seeds=d["seeds"][::-1]), dict(record_target={}), dict(all_bo3=True)):
                with self.assertRaises(ValueError):
                    audit([d, dict(d, **change)], [card])
            for cards in ([], [dict(card, advances=["A"]*6)], [dict(card, extra=[])], [None]):
                with self.assertRaises(ValueError):
                    audit([d, d], cards)
            with self.assertRaises(ValueError):
                audit([d, d], seed=42)
            sample.assert_not_called()
