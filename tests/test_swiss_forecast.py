import unittest
from datetime import date

import numpy as np

from pickem.swiss.exact_swiss import evaluate, sample_outcomes
from pickem.playoffs.knockout import KnockoutHistory
from pickem.optimization.optimize import bitplanes, pass_count, rank_roles, reassign, search
from pickem.swiss.swiss_forecast import adjust_maps, expand_form, major_veto
from pickem.evaluation.swiss_replay import score
from pickem.swiss.swiss_rules import round_pairings
from pickem.models.temporal_features import CURRENT_MAPS, Series


def fixture(all_bo3=False):
    seeds = list("ABCDEFGHIJKLMNOP")
    models = []
    for w in (.3, .7):
        x = np.triu(np.full((16, 16), w - .5), 1)
        models.append(dict(weight=w, bo3=(.5 + x - x.T).tolist(), bo1=(.5 - x + x.T).tolist()))
    return dict(seeds=seeds, models=models, date="2025-01-02", map_pool=CURRENT_MAPS,
                cards={"test": {"3-0": seeds[:2], "advances": seeds[2:8], "0-3": seeds[-2:]}},
                all_bo3=all_bo3)


def reference(data, count):
    rng = np.random.default_rng(107)
    ids = range(16)
    results = []
    for model in rng.choice(2, count, p=[.3, .7]):
        rec = [(0, 0)] * 16
        hist = [set() for _ in ids]
        for k in range(5):
            pairs = round_pairings(ids, k, rec, hist, dict(enumerate(ids)), data["all_bo3"])
            for a, b, fmt in pairs:
                if rng.random() >= data["models"][model][f"bo{fmt}"][a][b]:
                    a, b = b, a
                rec[a] = (rec[a][0] + 1, rec[a][1])
                rec[b] = (rec[b][0], rec[b][1] + 1)
                hist[a].add(b)
                hist[b].add(a)
        results.append([1 if r == (3, 0) else 2 if r[0] == 3 else 3 if r == (0, 3) else 0 for r in rec])
    return results


class SwissForecastTests(unittest.TestCase):
    def test_minimax_placement_and_independent_test(self):
        data = fixture()
        alt = fixture()
        alt["models"][0]["weight"] = 2
        original = search(data, None, 500, 42, 1)["finalists"][0]["card"]
        ranked = search(data, None, 500, 42, 28, role_models=[alt])["finalists"]
        self.assertEqual(len(ranked), 28)
        for row in ranked:
            card = row["card"]
            self.assertEqual(card["0-3"], original["0-3"])
            self.assertEqual(set(card["advances"] + card["3-0"]), set(original["advances"] + original["3-0"]))
            self.assertEqual(row["selection_by_model"][0], row["selection_rate"])
        scores = np.array([row["selection_by_model"] for row in ranked])
        loss = (scores.max(axis=0) - scores).max(axis=1)
        np.testing.assert_allclose(loss, [row["max_regret"] for row in ranked])
        self.assertAlmostEqual(loss.min(), loss[0])
        streams = np.random.SeedSequence(42).spawn(3)
        test = bitplanes(sample_outcomes(data, 500, streams[2]))
        best = ranked[0]
        masks = tuple(sum(1 << data["seeds"].index(t) for t in best["card"][slot])
                      for slot in ("3-0", "advances", "0-3"))
        self.assertEqual(best["held_out_pass_rate"], pass_count(masks, test) / 500)
        self.assertEqual(rank_roles(masks, [test, test])[0][1], 0)
        for bad in (dict(alt, date="2020-01-01"), dict(alt, all_bo3=True), dict(alt, completed=[[]]),
                    dict(alt, seeds=alt["seeds"][::-1])):
            with self.assertRaises(ValueError):
                search(data, None, 500, 42, 1, role_models=[bad])

    def test_replay_and_exact_with_form(self):
        data = dict(fixture(), form={"sd": .25, "samples": 64})
        seeds = data["seeds"]
        rec = dict.fromkeys(seeds, (0, 0))
        hist = {t: set() for t in seeds}
        rounds = []
        for k in range(5):
            pairs = round_pairings(seeds, k, rec, hist, {t: i for i, t in enumerate(seeds)})
            rounds.append([(a, b) for a, b, _ in pairs])
            for a, b, _ in pairs:
                rec[a] = (rec[a][0] + 1, rec[a][1])
                rec[b] = (rec[b][0], rec[b][1] + 1)
                hist[a].add(b)
                hist[b].add(a)
        card = data["cards"]["test"]
        result = score(data, card, rounds)
        self.assertEqual(score(data, result["actual"], rounds)["count"], 10)
        locked = evaluate(dict(data, completed=rounds))
        self.assertAlmostEqual(locked["cards"]["test"]["hit_distribution"][result["count"]], 1)
        partial = evaluate(dict(data, completed=rounds[:4]))
        self.assertEqual(partial["outcome_count"], 8)
        self.assertAlmostEqual(sum(partial["cards"]["test"]["hit_distribution"]), 1)
        with self.assertRaises(ValueError):
            score(data, card, rounds[:4])
        rounds[0][1] = rounds[0][0]
        with self.assertRaises(ValueError):
            score(data, card, rounds)

    def test_batch_matches_scalar_including_chunk_boundary(self):
        for mode in (False, True):
            data = fixture(mode)
            np.testing.assert_array_equal(sample_outcomes(data, 4101, 107), reference(data, 4101))

    def test_preserves_marginal_but_correlates_form(self):
        data = fixture()
        p = {f: np.array([m[f"bo{f}"] for m in data["models"]]) for f in (1, 3)}
        p[1][:, 1, 3], p[1][:, 3, 1] = 0, 1
        prior, probs = expand_form(np.array([.3, .7]), p, .25)
        np.testing.assert_allclose(prior.reshape(2, -1).sum(axis=1), [.3, .7])
        for f, values in probs.items():
            np.testing.assert_allclose(values.reshape(2, -1, 16, 16).mean(axis=1), p[f], atol=1e-12)
            np.testing.assert_allclose(values + values.transpose(0, 2, 1), 1)
        self.assertTrue(np.all(probs[1][:, 1, 3] == 0))
        likelihood = probs[1][:256, 0, 8]
        next_win = probs[3][:256, 0, 5]
        self.assertGreater(np.average(next_win, weights=likelihood), next_win.mean())

    def test_posterior_and_zero_form(self):
        data = fixture()
        np.testing.assert_array_equal(sample_outcomes(data, 100, 3),
                                      sample_outcomes(dict(data, form={"sd": 0}), 100, 3))
        data["completed"] = [[["A", "I"]]]
        base = evaluate(data, 150)
        mixed = evaluate(dict(data, form={"sd": .25}), 150)
        np.testing.assert_allclose(base["posterior_weights"], mixed["posterior_weights"])
        for args in ({"sd": -1}, {"sd": .25, "samples": 33}):
            with self.assertRaises(ValueError):
                evaluate(dict(data, form=args), 10)

    def test_map_weights(self):
        a = (np.zeros(7), np.arange(1, 8), np.arange(7, 0, -1))
        b = (np.zeros(7), np.ones(7), np.ones(7))
        for fmt, n in ((1, 7), (3, 35)):
            np.testing.assert_allclose(major_veto(b, b, fmt), np.full(n, 1 / n))
            np.testing.assert_allclose(major_veto(a, b, fmt), major_veto(b, a, fmt))
            self.assertAlmostEqual(major_veto(a, b, fmt).sum(), 1)
        self.assertGreater(major_veto(a, b, 1)[6], major_veto(a, b, 1)[0])

    def test_maps_pre_stage_only(self):
        data = fixture()
        history = KnockoutHistory()
        self.assertEqual(adjust_maps(data, history)["models"], data["models"])
        history.extend([Series("m", date(2025, 1, 1), "", "a", "b", 1, 1, (("nuke", 1),))])
        result = adjust_maps(data, history)
        for key in ("bo1", "bo3"):
            mat = np.array(result["models"][0][key])
            np.testing.assert_allclose(mat + mat.T, 1)
            self.assertGreater(mat[0, 1], data["models"][0][key][0][1])
        with self.assertRaises(ValueError):
            adjust_maps(result, history)
        with self.assertRaises(ValueError):
            adjust_maps(dict(data, date="2025-01-01"), history)

    def test_placement_search(self):
        options = reassign([(3, 252, 768), (5, 250, 768)])
        self.assertEqual(len(options), 28)
        self.assertTrue(all(a.bit_count() == 2 and b.bit_count() == 6 and a | b == 255 and c == 768
                            for a, b, c in options))
        data = dict(fixture(True), form={"sd": .25, "samples": 32})
        before = search(data, None, 500, 42, 1)
        after = search(data, None, 500, 42, 1, recheck=True)
        self.assertGreaterEqual(after["finalists"][0]["selection_rate"], before["finalists"][0]["selection_rate"])
