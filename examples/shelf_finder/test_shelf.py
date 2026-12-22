"""No checkpoint required. Run after fitting the included development policy."""

import json
import os
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import subprocess
import sys
import numpy as np

from shelf import (
    HERE,
    check_model,
    digest,
    inventory,
    measured_layers,
    read_csv,
    request_key,
    scores,
    shortlist,
)


class FinderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = inventory(HERE / "catalog.csv")
        cls.cfg = json.loads((HERE / "policy.json").read_text())

    def test_no_model(self):
        method, values = scores(
            self.items, ["Laminator", "???", "Tripod"], self.cfg, None
        )
        self.assertEqual(method, "lexical")
        top = [
            [
                r["title"]
                for r in shortlist(self.items, row, self.cfg["lexical"]["cutoff"])
            ]
            for row in values
        ]
        self.assertEqual(top[0][0], "Laminator")
        self.assertEqual(top[1], [])
        self.assertEqual(top[2][0], "Tripod")

    def test_exact_threshold_and_invalid(self):
        self.assertEqual(
            len(shortlist(self.items, np.array([0.5, 0.3, 0.2, 0.1]), 0.5)), 3
        )
        self.assertFalse(shortlist(self.items, np.array([0.5, np.nan]), 0.1))
        self.assertFalse(shortlist(self.items, np.array([0.5, 0.2]), 0.51))

    def test_calibration_binding(self):
        self.assertEqual(digest(self.items), self.cfg["catalog"])
        self.assertNotEqual(digest(self.items[::-1]), self.cfg["catalog"])

    def test_stdin_and_missing_model(self):
        cmd = [
            sys.executable,
            str(HERE / "shelf.py"),
            "--stdin",
            "--model",
            "absent-checkpoint",
        ]
        result = subprocess.run(
            cmd, input="Tripod\n???\n", text=True, capture_output=True, check=True
        )
        found, outside = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(found["method"], "lexical")
        self.assertEqual(found["shortlist"][0]["shelf"], "C4")
        self.assertEqual(outside["action"], "ask staff")

    @unittest.skipUnless(os.environ.get("SHELF_MODEL"), "set SHELF_MODEL for replay")
    def test_locked_cli_replay(self):
        data = json.loads((HERE / "expected.json").read_text())
        rows = read_csv(HERE / "holdout.csv", "expected request kind")
        for mode in ("lexical", "hybrid", "semantic"):
            cmd = [
                sys.executable,
                str(HERE / "shelf.py"),
                "--model",
                os.environ["SHELF_MODEL"],
                "--method",
                mode,
                "--stdin",
            ]
            run = subprocess.run(
                cmd,
                input="".join(r["request"] + "\n" for r in rows),
                text=True,
                capture_output=True,
                check=True,
            )
            for case, line, expected in zip(
                rows, run.stdout.splitlines(), data[mode]["shortlists"], strict=True
            ):
                result = json.loads(line)
                self.assertEqual(result["method"], mode)
                self.assertEqual(result["request"], case["request"])
                self.assertEqual([item["id"] for item in result["shortlist"]], expected)

    def test_layers_and_profile(self):
        session = SimpleNamespace(layers=(2, 4, 6), profile="test")
        self.assertEqual(measured_layers(session), (2, 4, 6))
        self.assertEqual(measured_layers(session, [4, 6, 4]), (4, 6))
        with self.assertRaisesRegex(ValueError, "measured layers"):
            measured_layers(session, [7])
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            check_model(session, self.cfg)

    def test_bad_inventory_and_stale_policy(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "changed.csv"
            text = (HERE / "catalog.csv").read_text()
            path.write_text(text.replace("C01,", "C02,"))
            with self.assertRaisesRegex(ValueError, "distinct"):
                inventory(path)
            path.write_text(text.replace("Tripod", "Stand"))
            run = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "shelf.py"),
                    "--catalog",
                    str(path),
                    "Tripod",
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Catalog differs", run.stderr)

    def test_panels(self):
        rows = read_csv(HERE / "holdout.csv", "expected request kind")
        self.assertEqual(sum(r["expected"] == "-" for r in rows), 24)
        self.assertFalse(
            set(self.cfg["reserved"]) & {request_key(r["request"]) for r in rows}
        )
        for item in self.items:
            self.assertEqual(
                [r["kind"] for r in rows if r["expected"] == item["id"]],
                ["direct", "indirect"],
            )


if __name__ == "__main__":
    unittest.main()
