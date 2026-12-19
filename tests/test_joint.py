import unittest
from itertools import combinations

import numpy as np

from pickem.swiss.exact_swiss import sample_outcomes
from pickem.optimization.local_search import suggest_card
from pickem.optimization.optimize import joint_search, neighbors, rank_cards, search
from tests.test_swiss_forecast import fixture


class JointTests(unittest.TestCase):
    def test_packed_swaps_match_direct_recount(self):
        rng = np.random.default_rng(93)
        for size in (7, 100, 509):
            draws = rng.integers(0, 4, size=(size, 16))
            start = rng.permutation(np.repeat(np.arange(4), [6, 2, 6, 2]))

            def passed(roles):
                return np.count_nonzero(((draws == roles) & (roles > 0)).sum(axis=1) >= 5)

            roles = start.copy()
            for _ in range(8):
                best, updated = passed(roles), roles
                for a, b in combinations(range(16), 2):
                    swapped = roles.copy()
                    swapped[a], swapped[b] = roles[b], roles[a]
                    count = passed(swapped)
                    if count > best:
                        best, updated = count, swapped
                if updated is roles:
                    break
                roles = updated
            np.testing.assert_array_equal(suggest_card(draws, start), roles)

    def test_criteria_can_disagree(self):
        tickets = [(i,) for i in range(4)]
        counts = np.array([[100, 65, 40], [90, 55, 55], [80, 70, 60], [100, 70, 41]])
        order, regret = rank_cards(tickets, counts)
        self.assertEqual(order["regret"][0], 1)
        self.assertEqual(order["floor"][0], 2)
        self.assertEqual(order["mean"][0], 3)
        self.assertEqual(list(regret), [20, 15, 20, 19])

    def test_exchanges_cover_every_slot_and_bench(self):
        ticket = (3, 252, 768)
        pool = set(neighbors(ticket))
        self.assertEqual(len(pool), 88)
        for card in pool:
            self.assertEqual([x.bit_count() for x in card], [2, 6, 2])
            self.assertEqual((card[0] | card[1] | card[2]).bit_count(), 10)
        for group in range(3):
            self.assertTrue(any(t[group] & 1024 for t in pool))

    def test_inputs_and_incompatible_options(self):
        d = fixture()
        for change in [dict(date="2027-03-16"), dict(seeds=d["seeds"][::-1]),
                       dict(all_bo3=True), dict(completed=[[["A", "I"]]])]:
            with self.assertRaises(ValueError):
                search(d, None, 100, 42, 1, joint_models=[dict(d, **change)])
        for kw in [dict(recheck=True), dict(precise_roles=True), dict(role_models=[d]),
                   dict(criterion="bad")]:
            with self.assertRaises(ValueError):
                search(d, None, 100, 42, 1, joint_models=[d], **kw)
        with self.assertRaises(ValueError):
            search(d, None, 100, 42, 1, criterion="floor")

    def test_independent_test_and_order_invariance(self):
        d, alt = fixture(), fixture()
        alt["models"][0]["weight"] = 4.0
        first = search(d, None, 500, 13, 3, joint_models=[alt])
        other = joint_search([alt, d], 500, 13, 3)
        self.assertEqual(first["finalists"][0], first["comparison"]["regret"])
        self.assertEqual([r["card"] for r in first["finalists"]], [r["card"] for r in other["finalists"]])
        for i, model in enumerate((d, alt)):
            test = sample_outcomes(model, 500, np.random.SeedSequence(13).spawn(3)[2])
            for row in first["finalists"]:
                roles = [j for j, slot in enumerate(("3-0", "advances", "0-3"), 1) for t in row["card"][slot]]
                ids = [d["seeds"].index(t) for slot in ("3-0", "advances", "0-3") for t in row["card"][slot]]
                rate = np.mean((test[:, ids] == roles).sum(axis=1) >= 5)
                self.assertEqual(rate, row["held_out_by_model"][i])

    def test_identical_forecasts(self):
        d = fixture(True)
        result = joint_search([d, d], 150, 42, 1, "mean")
        rows = list(result["comparison"].values())
        self.assertEqual(result["finalists"][0]["max_regret"], 0.)
        self.assertTrue(all(r == rows[0] for r in rows))
        self.assertEqual(rows[0]["held_out_floor"], rows[0]["held_out_pass_rate"])
