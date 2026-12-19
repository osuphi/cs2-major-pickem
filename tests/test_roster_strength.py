import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pickem.models.lineup_net import Lineups
from pickem.models.roster_strength import RosterFeatures, _fit_ratings, roster_forecast
from pickem.models.temporal_features import Series, read_series


DAY = date(2026, 1, 15)
FIELD = list("abcdefghijklmnop")


def snapshot():
    book = Lineups(None)
    for i in range(12):
        when = DAY - timedelta(days=335 - 30 * i)
        table = {t: (np.log(k+1), 4 - k/10, frozenset(t + str(j) for j in range(5)))
                 for k, t in enumerate(FIELD[:-1])}
        book.tables.append(table)
        book.asof.append(when)
        book.published.append(when)
    return book


def games():
    rng = np.random.default_rng(12)
    matches = []
    for i in range(1560):
        a, b = rng.choice(FIELD, 2, replace=False)
        won = int(rng.random() < (.62 if a < b else .38))
        score = (13, 7) if won else (10, 13)
        matches.append(Series(str(i), DAY - timedelta(days=315-i//5), "", a, b, 1, won,
                              (("nuke", won),), round_scores=(score,)))
    return matches


def fixture():
    matrix = np.full((16, 16), .5)
    matrix[0, 15], matrix[15, 0] = .7, .3
    return dict(seeds=FIELD, date=str(DAY), models=[dict(weight=1., bo1=matrix.tolist(), bo3=matrix.tolist())])


class RosterTests(unittest.TestCase):
    def test_credit_follows_shared_players_and_pairs(self):
        book = snapshot()
        features = RosterFeatures(book)
        a, _ = features.at("a", DAY)
        mix, _ = features.at("b", DAY, frozenset(["a0", "a1", "a2", "b3", "b4"]))
        common = set(a) & set(mix)
        self.assertEqual(sum(k[0] == "player" for k in common), 3)
        self.assertEqual(sum(k[0] == "pair" for k in common), 3)
        self.assertFalse(any(k[0] == "team" for k in common))
        self.assertEqual(len(RosterFeatures(book, False).at("a", DAY)[0]), 1)

    def test_shared_handles_do_not_transfer(self):
        book = snapshot()
        book.tables[-1]["b"] = book.tables[-1]["a"]
        features = RosterFeatures(book)
        self.assertFalse(set(features.at("a", DAY)[0]) & set(features.at("b", DAY)[0]))
        self.assertIsNone(features.at("a", DAY + timedelta(days=43))[1])

    def test_no_information_from_future(self):
        data, book, rows = fixture(), snapshot(), games()
        result = roster_forecast(data, rows, book)
        future = replace(rows[0], key="future", day=DAY)
        book.tables.append({})
        book.published.append(DAY)
        book.asof.append(DAY)
        self.assertEqual(result, roster_forecast(data, rows + [future], book))
        self.assertEqual(result["roster_fit"]["blocks"], 6)
        self.assertEqual(result["roster_fit"]["pairs"], 105)
        self.assertEqual(result["roster_fit"]["scored_series"], len(rows))
        self.assertEqual(sum(m["weight"] for m in result["models"]), 1)
        for fmt in ("bo1", "bo3"):
            p = np.asarray(result["models"][1][fmt])
            np.testing.assert_allclose(p + p.T, 1.)
            self.assertEqual(p[0, 15], .7)
        with self.assertRaises(ValueError):
            roster_forecast(result, rows, book)
        with self.assertRaises(ValueError):
            roster_forecast(data, rows, book, rosters=[dict(team="a", players=list("12345"), published=str(DAY))])

    def test_no_rank_fallback(self):
        data = fixture()
        result = roster_forecast(data, games(), Lineups(None))
        self.assertEqual(result["models"], data["models"])
        self.assertEqual(result["roster_fit"]["pairs"], 0)

    def test_score_signal_is_separate_from_winner(self):
        rows = games()
        features = RosterFeatures(snapshot())
        before = _fit_ratings(rows, DAY, features, {}, set())
        after = _fit_ratings([replace(m, round_scores=()) for m in rows], DAY, features, {}, set())
        self.assertAlmostEqual(before("a")[0], after("a")[0])
        self.assertNotEqual(before("a")[2], after("a")[2])

    def test_round_scores_must_match_maps_and_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matches.jsonl"
            row = dict(id=1, first="A", second="B", date=str(DAY), won=1, best_of=3,
                       maps=[["nuke", 1], ["mirage", 0], ["inferno", 1]])
            valid = [[13, 6], [8, 13], [16, 14]]
            path.write_text(json.dumps(dict(row, round_scores=valid)))
            self.assertEqual(read_series(path)[0].round_scores[2], (16, 14))
            for scores in (valid[:2], valid[::-1][:1] + [[16, 14], [8, 13]],
                           [[13, 13]] + valid[1:], [[13, -1]] + valid[1:]):
                path.write_text(json.dumps(dict(row, round_scores=scores)))
                with self.assertRaises(ValueError):
                    read_series(path)
