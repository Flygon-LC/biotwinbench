"""Public information boundary, execution limits, calibration and one-shot scoring."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from biotwinbench.discovery import hidden


class TestHidden(unittest.TestCase):
    def test_public_boundary(self):
        p, g = hidden.make(31)
        self.assertEqual((p, g), hidden.make(31))
        other, _ = hidden.make(32)
        self.assertNotEqual(other["packet_id"], p["packet_id"])
        self.assertEqual(
            set(p),
            {
                "protocol",
                "prompt",
                "submission",
                "grammar",
                "width",
                "observations",
                "probes",
                "packet_id",
            },
        )
        self.assertEqual(len(p["observations"]), 196)
        self.assertEqual(len(p["probes"]), 28)
        seen = set()
        for rows in (
            p["observations"],
            p["probes"],
            g["sample"],
            g["shift"],
            g["reverse"],
        ):
            inputs = {tuple(row[0]) for row in rows}
            self.assertEqual(len(inputs), len(rows))
            self.assertTrue(inputs.isdisjoint(seen))
            seen.update(inputs)
        with self.assertRaises(ValueError):
            hidden.evaluate(other, g, {"packet_id": p["packet_id"], "expression": 1})
        p["observations"][0][1] = 999.0
        with self.assertRaises(ValueError):
            hidden.evaluate(p, g, {"packet_id": p["packet_id"], "expression": 1})

    def test_public_fit_and_oracle(self):
        p, g = hidden.make(2)
        # No private file, generator parameters or target rows passed to the fit.
        fitted = hidden.control(json.loads(json.dumps(p)))
        scores = hidden.evaluate(p, g, fitted)
        self.assertGreater(scores["worst_transfer_skill"], 0.60)
        for split in scores["splits"].values():
            self.assertEqual(
                set(split["baseline_rmse"]), {"linear", "quadratic", "nearest7"}
            )
            self.assertAlmostEqual(
                split["skill"], 1 - split["rmse"] / min(split["baseline_rmse"].values())
            )
        oracle = hidden.evaluate(
            p, g, {"packet_id": p["packet_id"], "expression": g["oracle"]}
        )
        self.assertAlmostEqual(oracle["worst_transfer_skill"], 1.0)
        self.assertLess(scores["worst_transfer_skill"], oracle["worst_transfer_skill"])

    def test_interpreter(self):
        y = hidden.compile_model(["add", ["sin", ["x", 0]], ["gt", ["x", 1], 0.0]])
        self.assertAlmostEqual(y([math.pi / 2, 1.0]), 2.0)
        deep = 1
        for _ in range(24):
            deep = ["neg", deep]
        for expr in (
            deep,
            ["sum"] + [0.0] * 1024,
            True,
            ["x", False],
            ["x", 6],
            ["x", -1],
            ["max", 1],
            ["sum"],
            ["add", 0, 1, 2],
            ["exec", "x"],
            ["const", 0],
            "x",
            {},
            [],
            1001,
            math.inf,
            math.nan,
        ):
            with self.subTest(expr=str(expr)[:60]), self.assertRaises(ValueError):
                hidden.compile_model(expr)
        with self.assertRaises(ValueError):
            hidden.compile_model(["sq", ["sq", 1000]])([])

    def test_round_lock(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "round"
            model = Path(td) / "candidate.json"
            metadata = hidden.generate(folder)
            self.assertEqual(metadata["mode"], "blind")
            with self.assertRaises(FileExistsError):
                hidden.generate(folder)
            packet = hidden.read(folder / "public.json")
            hidden.write(model, {"packet_id": packet["packet_id"], "expression": 0})
            result = hidden.grade(folder, model)
            self.assertEqual(result, hidden.read(folder / "result.json"))
            with self.assertRaises(FileExistsError):
                hidden.grade(folder, model)
            malformed = Path(td) / "duplicate.json"
            malformed.write_text('{"expression":1,"expression":2}')
            with self.assertRaises(ValueError):
                hidden.read(malformed)

    def test_failed_numeric_claim_irreversible(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "round"
            model = Path(td) / "candidate.json"
            p = hidden.generate(folder)
            hidden.write(
                model, {"packet_id": p["packet_id"], "expression": ["sq", ["sq", 1000]]}
            )
            with self.assertRaises(ValueError):
                hidden.grade(folder, model)
            self.assertTrue((folder / "claimed").is_file())
            self.assertFalse((folder / "result.json").exists())
