import unittest

import numpy as np

from pickem.playoffs.bracket import CARDS, PATHS, challenges, distribution, recommend, robust_card


def fixture():
    return {
        "seeds": list("ABCDEFGH"),
        "models": [{"weight": 1, "bo3": np.full((8, 8), 0.5).tolist()}],
        "playoffs": {"quarters": [["A", "B"], ["C", "D"], ["E", "F"], ["G", "H"]],
                     "final_bo": 5},
    }


class PlayoffTests(unittest.TestCase):
    def test_minimax_regret_across_models(self):
        field = list("ABCDEFGH")
        rng = np.random.default_rng(81)
        masses = rng.dirichlet(np.ones(128), size=4)
        result = robust_card(field, dict(enumerate(masses)))
        chances = (challenges(CARDS, CARDS).sum(axis=2) >= 2) @ masses.T
        losses = chances.max(axis=0) - chances
        self.assertAlmostEqual(result["max_regret"], losses.max(axis=1).min())
        picks = result["quarter_winners"] + result["finalists"] + [result["champion"]]
        index = CARDS.tolist().index([field.index(t) for t in picks])
        np.testing.assert_allclose(list(result["success_by_model"].values()), chances[index])
        self.assertAlmostEqual(result["success_probability"], chances[index].mean())

    def test_uniform_and_legal(self):
        field, mass, _ = distribution(fixture())
        self.assertEqual(len(np.unique(CARDS, axis=0)), 128)
        np.testing.assert_allclose(mass, np.full(128, 1 / 128))
        for path in PATHS:
            self.assertEqual(set(path[4]), set(path[:2, 0]))
            self.assertEqual(set(path[5]), set(path[2:4, 0]))
            self.assertEqual(set(path[6]), set(path[4:6, 0]))
        for target in (1, 2, 3):
            result = recommend(field, mass, target)
            self.assertAlmostEqual(sum(result["tasks_distribution"][target:]),
                                   result["success_probability"])
            self.assertAlmostEqual(result["task_probabilities"]["quarters"], 11 / 16)
            self.assertAlmostEqual(result["task_probabilities"]["semis"], 7 / 16)
            self.assertAlmostEqual(result["task_probabilities"]["title"], 1 / 8)

    def test_champion_can_save_a_single_quarter_hit(self):
        card = np.array([[0, 2, 4, 6, 0, 4, 0]])
        outcomes = np.array([[0, 3, 5, 7, 0, 7, 0], [0, 2, 5, 7, 2, 5, 2]])
        self.assertEqual(challenges(card, outcomes).tolist(),
                         [[[False, True, True], [True, False, False]]])

    def test_bo5_and_reversal(self):
        data = fixture()
        matrix = data["models"][0]["bo3"]
        for j in range(1, 8):
            matrix[0][j], matrix[j][0] = .784, .216  # 70% per map
        for fmt, final in ((3, .784), (5, .83692)):
            data["playoffs"]["final_bo"] = fmt
            _, mass, _ = distribution(data)
            self.assertAlmostEqual(mass[CARDS[:, 6] == 0].sum(), .784**2 * final)

    def test_swiss_form_and_validation(self):
        data = fixture()
        data["playoffs"]["swiss"] = [["A", "B", 2, 0]]
        _, frozen, _ = distribution(data)
        np.testing.assert_allclose(frozen, np.full(128, 1 / 128))
        _, mass, weights = distribution(data, "adaptive", draws=512)
        self.assertAlmostEqual(mass.sum(), 1)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertGreater(mass[CARDS[:, 0] == 0].sum(), .5)
        data["playoffs"]["swiss"].append(["B", "A", 2, 1])
        with self.assertRaises(ValueError):
            distribution(data)
        data["playoffs"]["swiss"] = []
        data["playoffs"]["quarters"][1][0] = "A"
        with self.assertRaises(ValueError):
            distribution(data)
