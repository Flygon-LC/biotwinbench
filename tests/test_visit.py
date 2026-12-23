"""Exercise fixed weights, aggregate scoring, archive integrity and the local demo."""

import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copytree
from statistics import fmean, pvariance
from unittest.mock import patch

from biotwinbench import cli
from biotwinbench.challenge import visit, visit_engine
from biotwinbench.challenge.twin_v2 import read
from scripts.build_visit import summarize
from scripts.paired_visit import compare


class VisitChecks(unittest.TestCase):
    def setUp(self):
        self.root = visit.default_root()
        self.packet = read(self.root / "packet.json")
        self.answer = read(self.root / "starter.json")

    def test_raw_and_centered_errors(self):
        weights = [0.25, 0.75] + [0] * 6
        rows = [[[i + j, i / 2 - j] + [0] * 6 for j in range(3)] for i in range(1, 9)]
        self.answer["weights"] = {k: weights for k in visit_engine.CHANNELS}
        result = visit_engine.evaluate(self.packet, self.answer, summarize(rows))
        for j, k in enumerate(visit_engine.CHANNELS):
            b = [r[j][0] for r in rows]
            e = [r[j][0] * 0.25 + r[j][1] * 0.75 for r in rows]

            def raw(x):
                return fmean(u * u for u in x)

            expected = 25 * raw(b) / (raw(b) + raw(e)) + 75 * pvariance(b) / (
                pvariance(b) + pvariance(e)
            )
            self.assertAlmostEqual(result["parts"][k], expected, places=5)
            self.assertAlmostEqual(result["rmse"][k], math.sqrt(raw(e)), places=5)

    def test_invalid_blends(self):
        for row in (
            [0] * 8,
            [0.5, 0.5],
            [True] + [0] * 7,
            [2, -1] + [0] * 6,
            [float("nan")] + [0] * 7,
        ):
            self.answer["weights"]["lean"] = row
            with self.assertRaises(ValueError):
                visit_engine.validate(self.packet, self.answer)
        with self.assertRaises(ValueError):
            visit_engine.validate(self.packet, self.answer | {"extra": "x"})
        with self.assertRaises(ValueError):
            visit_engine.validate(self.packet, self.answer | {"hypothesis": " "})

    def test_archive(self):
        board, details = visit.replay(self.root)
        self.assertEqual(board, read(self.root / "results.json"))
        self.assertEqual(details, read(self.root / "diagnostics.json"))
        self.assertEqual([r["rank"] for r in board["rows"]], [1, 2, 3, 4, 5, 6, None])
        self.assertEqual(board["rows"][-1]["score"], None)
        self.assertEqual(board["rows"][0]["score"], 54.859970)
        self.assertEqual(
            max(board["rows"][:-1], key=lambda r: r["visit"])["slug"], "fable"
        )
        self.assertEqual(visit_engine.cumulative(50, 60), 51)
        self.assertEqual(visit_engine.cumulative(50, None), None)
        self.assertLess(board["paired"]["neutral"]["lower"], 0)
        self.assertGreater(board["paired"]["neutral"]["upper"], 0)

    def test_paired_same_participant(self):
        rows = [[[i + j] * 8 for j in range(3)] for i in range(1, 20)]
        with patch("scripts.paired_visit.RESAMPLES", 50):
            for v in compare(rows).values():
                self.assertEqual(set(v.values()), {0})

    def test_changed_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "visit"
            copytree(self.root, root)
            for name in [
                "packet.json",
                "model.json",
                "moments.json",
                "paired.json",
                "submissions/neon.json",
                "manifest.json",
            ]:
                path = root / name
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with self.assertRaises(ValueError):
                    visit.replay(root)
                path.write_bytes(raw)

    def test_forecast_interface(self):
        demo = self.run_cli("--example")
        self.assertEqual(set(demo["next_visit_kg"]), set(visit_engine.CHANNELS))
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "experiment"
            path = Path(td) / "inputs.json"
            path.write_text(json.dumps(demo["invented_inputs"]))
            self.assertEqual(
                self.run_cli("--forecast", str(path))["next_visit_kg"],
                demo["next_visit_kg"],
            )
            with redirect_stdout(StringIO()):
                self.assertEqual(cli.main(["visit", "--init", str(folder)]), 0)
            self.assertTrue((folder / "visit_engine.py").exists())
            self.assertEqual(
                self.run_cli("--submission", str(folder / "answer.json"))["unranked"][
                    "visit"
                ],
                50.451849,
            )
        with self.assertRaises(ValueError):
            visit.simulate(self.root, demo["invented_inputs"] | {"target": [6, 7, 8]})

    def run_cli(self, *args):
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["visit", *args]), 0)
        return json.loads(out.getvalue())
