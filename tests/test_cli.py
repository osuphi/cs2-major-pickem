"""Exercise installed command dispatch and the public package boundary."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from pathlib import Path

from pickem.cli import COMMANDS, main
from pickem.optimization.optimize import search
from tests.test_swiss_forecast import fixture


class CommandTests(unittest.TestCase):
    def test_all_help_pages(self):
        self.assertEqual(len(COMMANDS), 16)
        for command in COMMANDS:
            with self.subTest(command=command), redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as exited:
                    main([command, "--help"])
                self.assertEqual(exited.exception.code, 0)
                self.assertIn(f"pickem {command}", output.getvalue())

    def test_reject_unknown_command(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exited:
            main(["missing"])
        self.assertEqual(exited.exception.code, 2)

    def test_optimize_matches_api(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            path = Path(folder) / "my forecast.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            main(["optimize", str(path), "--draws", "128", "--seed", "88", "--top", "1"])
        expected = search(data, None, count=128, seed=88, top=1)
        self.assertEqual(json.loads(output.getvalue()), json.loads(json.dumps(expected)))

    def test_enumerator_source_is_packaged(self):
        self.assertTrue(files("pickem.optimization").joinpath("shortlist.cpp").is_file())
