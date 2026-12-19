import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from pickem.evaluation.prospective import freeze, review
from pickem.swiss.swiss_rules import round_pairings
from tests.test_swiss_forecast import fixture


def scripted(seeds):
    rank = {name: i for i, name in enumerate(seeds)}
    rec = {name: (0, 0) for name in seeds}
    history = {name: set() for name in seeds}
    rounds = []
    for i in range(5):
        pairs = round_pairings(seeds, i, rec, history, rank)
        rounds.append([[a, b] for a, b, _ in pairs])
        for a, b, _ in pairs:
            history[a].add(b)
            history[b].add(a)
            rec[a] = rec[a][0]+1, rec[a][1]
            rec[b] = rec[b][0], rec[b][1]+1
    return rounds


class ProspectiveTests(unittest.TestCase):
    def test_archive(self):
        deadline = datetime(2025, 1, 2, tzinfo=timezone.utc)
        d = fixture()
        with tempfile.TemporaryDirectory() as folder, patch("pickem.evaluation.prospective._now", return_value=deadline-timedelta(days=1)):
            path = Path(folder)/"snapshot.json"
            digest = freeze(path, [d, d], deadline, 200)
            games = scripted(d["seeds"])
            self.assertEqual(set(review(path, games, digest)), {"joint", "strength", "seeds"})
            with self.assertRaises(FileExistsError):
                freeze(path, [d, d], deadline, 200)
            with self.assertRaises(ValueError):
                review(path, games, "different")
            content = json.loads(path.read_text())
            content["record"]["seed"] = 23
            path.write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                review(path, games)

    def test_late_forecast(self):
        d = fixture()
        deadline = datetime(2025, 1, 2, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"snapshot.json"
            with patch("pickem.evaluation.prospective._now", side_effect=[deadline-timedelta(seconds=2), deadline]):
                with self.assertRaises(ValueError):
                    freeze(path, [d,d], deadline, 200)
            self.assertFalse(path.exists())
