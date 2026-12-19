import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pickem.swiss.exact_swiss import evaluate, model_inputs, sample_outcomes
from pickem_experiments.opening import adjust_openers
from pickem.optimization.optimize import search
from pickem.optimization.placements import compare, pair_cells
from pickem.swiss.swiss_rules import round_pairings
from pickem.models.temporal_features import Series, read_series
from tests.test_swiss_forecast import fixture
from pickem.swiss.unbeaten import distribution, paths, report


class UnbeatenTests(unittest.TestCase):
    def test_exact_mass_and_impossible_opponents(self):
        data = fixture()
        for model in data["models"]:
            for name in ("bo1", "bo3"):
                model[name] = np.full((16, 16), .5).tolist()
        first, second, third, joint = distribution(data)
        np.testing.assert_allclose(first, .5)
        np.testing.assert_allclose(second.sum(axis=1), .5)
        np.testing.assert_allclose(third.sum(axis=1), .25)
        np.testing.assert_allclose((joint + joint.T).sum(axis=1), .125)
        self.assertAlmostEqual(joint.sum(), 1.)
        self.assertEqual(np.trace(joint, offset=8), 0)
        self.assertEqual(len(report(data)["pairs"]), 120)

    def test_paths_against_reference(self):
        bits, a, b, c, d = paths()
        ids = range(16)
        for row in np.random.default_rng(7).choice(65536, 512, replace=False):
            x, y = divmod(row, 256)
            rec, hist = [(0, 0)] * 16, [set() for _ in ids]
            for k, results in enumerate((bits[x], bits[y])):
                pairs = round_pairings(ids, k, rec, hist, dict(enumerate(ids)))
                if k == 1:
                    pairs.sort(key=lambda pair: -rec[pair[0]][0])
                    self.assertEqual([(i, j) for i, j, _ in pairs], list(zip(a[x], b[x])))
                for (i, j, _), bit in zip(pairs, results):
                    w, l = (j, i) if bit else (i, j)
                    rec[w] = (rec[w][0] + 1, rec[w][1])
                    rec[l] = (rec[l][0], rec[l][1] + 1)
                    hist[i].add(j)
                    hist[j].add(i)
            pairs = round_pairings(ids, 2, rec, hist, dict(enumerate(ids)))
            self.assertEqual([(i, j) for i, j, _ in pairs if rec[i] == (2, 0)],
                             list(zip(c[row], d[row])))

    def test_exact_agrees_with_simulation(self):
        for all_bo3 in (False, True):
            data = dict(fixture(all_bo3), opening=[.7, -.2] * 4)
            joint = distribution(data)[-1]
            cells = pair_cells(sample_outcomes(data, 30000, 41))
            empirical = np.bincount(cells, minlength=256).reshape(16, 16) / len(cells)
            np.testing.assert_allclose(joint, empirical, atol=.006, rtol=0)

    def test_opening_only_and_posterior(self):
        data = fixture(True)
        changed = dict(data, opening=[.5] * 8)
        weights, matrices = model_inputs(changed)
        np.testing.assert_array_equal(matrices[3], model_inputs(data)[1][3])
        self.assertTrue(np.all(matrices[0][:, 0, 8] > matrices[3][:, 0, 8]))
        partial = dict(changed, completed=[[["A", "I"]]])
        posterior = weights * matrices[0][:, 0, 8]
        np.testing.assert_allclose(evaluate(partial, 100)["posterior_weights"], posterior / posterior.sum())
        _, expanded = model_inputs(dict(changed, form={"sd": .25, "samples": 32}))
        np.testing.assert_allclose(expanded[0].reshape(2, 32, 16, 16).mean(axis=1), matrices[0])
        with self.assertRaises(ValueError):
            distribution(partial)
        with self.assertRaises(ValueError):
            distribution(dict(data, opening=[0.] * 7))

    def test_placements_retain_teams_and_score_independently(self):
        data = fixture()
        card = data["cards"]["test"]
        choices = compare(data, card, 501, 44)
        self.assertEqual(len(choices), 28)
        self.assertEqual(sum(c["original"] for c in choices), 1)
        for option in choices:
            pick = option["card"]
            self.assertEqual(pick["0-3"], card["0-3"])
            self.assertEqual(set(pick["3-0"] + pick["advances"]), set(card["3-0"] + card["advances"]))
        top = choices[0]
        stream = np.random.SeedSequence(44).spawn(5)[4]
        result = evaluate(dict(data, cards={"picked": top["card"]}), 501, stream)
        self.assertAlmostEqual(top["held_out_pass_rate"], result["cards"]["picked"]["pass_probability"])
        output = search(data, None, 501, 44, 2, precise_roles=True)
        self.assertEqual(output["role_options"], 28)
        self.assertEqual(output["initial_card"], search(data, None, 501, 44, 1)["finalists"][0]["card"])

    def test_history_scope_and_missing_events(self):
        data = fixture()
        day = date.fromisoformat(data["date"])
        games = [Series(str(i), day - timedelta(days=450-i), str(i//5), "a", "b", 3, int(i%3 == 1), ())
                 for i in range(400)]
        prior = adjust_openers(data, games)
        later = [Series("new", day, "E", "a", "b", 1, 1, ())]
        self.assertEqual(adjust_openers(data, games + later), prior)
        with self.assertRaises(ValueError):
            adjust_openers(prior, games)
        with self.assertRaises(ValueError):
            adjust_openers(data, [])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "a.jsonl"
            file.write_text(json.dumps(dict(id=1, date=str(day), first="a", second="b", won=1,
                                            best_of=3, event="event-one")))
            self.assertEqual(read_series(file)[0].event, "event-one")
