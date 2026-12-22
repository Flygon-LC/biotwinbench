"""Check the human function round against its plan and direct prediction errors."""

import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from statistics import fmean, pstdev

from biotwinbench.challenge import function_score as score
from biotwinbench.challenge import function_trial as trial
from biotwinbench.challenge.aging_passages import same

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evals/aging_function"


class FunctionScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = json.loads((ARCHIVE / "packet.json").read_bytes())
        cls.weights = {t: [0] * len(cols) for t, cols in cls.packet["features"].items()}

    def test_commitment_and_development_packet(self):
        lock = json.loads((ARCHIVE / "commitment.json").read_bytes())
        self.assertEqual(
            set(lock["files"]),
            {
                "biotwinbench/challenge/function_score.py",
                "scripts/build_function.py",
                "spec/function_plan.md",
                "evals/aging_function/packet.json",
                "evals/aging_function/sources.json",
            },
        )
        for name, digest in lock["files"].items():
            with self.subTest(name=name):
                self.assertEqual(
                    hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest
                )
        self.assertEqual(self.packet["track"], "aging-function-1")
        self.assertEqual(set(self.packet["development"]), {"knee", "lung", "grip"})
        self.assertEqual(set(self.weights), set(score.TASKS))
        for task in score.TASKS:
            cols = self.packet["features"][task]
            self.assertEqual(cols, score.features(task))
            self.assertEqual(len(cols), 24 if task == "knee" else 21)
            self.assertEqual(
                sum(c.endswith("telomere") for c in cols), 3 if task == "knee" else 0
            )
            panel = self.packet["development"][task]
            self.assertEqual(set(panel), {"n", "sd", "scale", "cross"})
            matrix = panel["cross"]
            self.assertEqual(len(matrix), len(cols) + 1)
            for i, row in enumerate(matrix):
                self.assertEqual(len(row), len(matrix))
                self.assertAlmostEqual(row[i], 1)
                self.assertEqual(row, [other[i] for other in matrix])

    def test_submission_format_and_limits(self):
        packet_id = self.packet["packet_id"]
        answer = {
            "packet_id": packet_id,
            "hypothesis": "Reference",
            "weights": self.weights,
        }

        def parse(**changes):
            return score.parse(json.dumps({**answer, **changes}).encode(), packet_id)

        bounds = {t: [-0.5, 0.5, *v[2:]] for t, v in self.weights.items()}
        self.assertEqual(parse(weights=bounds, hypothesis="a" * 1500), bounds)
        for change in [
            {"packet_id": "wrong"},
            {"extra": 0},
            {"hypothesis": "  "},
            {"hypothesis": "a" * 1501},
            {"hypothesis": 1},
            {"weights": []},
            {"weights": {**self.weights, "extra": []}},
            {"weights": {k: v for k, v in self.weights.items() if k != "grip"}},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse(**change)
        for task, values in self.weights.items():
            for bad in [values[1:], values + [0], "0" * len(values)]:
                with self.subTest(task=task, bad=bad), self.assertRaises(ValueError):
                    parse(weights={**self.weights, task: bad})
        for bad in [
            False,
            True,
            "0",
            None,
            0.50001,
            -0.50001,
            math.nan,
            math.inf,
            -math.inf,
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(
                    weights={**self.weights, "lung": [bad, *self.weights["lung"][1:]]}
                )
        raw = json.dumps(answer).encode()
        self.assertEqual(score.parse(raw.ljust(16384), packet_id), self.weights)
        for bad in [raw.ljust(16385), b"\xff", b"[", b"null"]:
            with self.assertRaises(ValueError):
                score.parse(bad, packet_id)
        for key in (b'"hypothesis":', b'"knee":'):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                score.parse(raw.replace(key, key + b"null," + key), packet_id)

    def test_control_feature_blocks_and_ridge_penalty(self):
        development = self.packet["development"]
        controls = score.controls(development)
        blocks = {"base": (), "blood": (0,), "age": (0, 1), "tissue": (0, 2)}
        self.assertEqual(set(controls), set(blocks))
        for task, panel in development.items():
            c = panel["cross"]
            width = 8 if task == "knee" else 7
            for name, groups in blocks.items():
                weights = controls[name][task]
                self.assertEqual(len(weights), 3 * width)
                for i, w in enumerate(weights):
                    if i // width not in groups:
                        self.assertEqual(w, 0)
                    else:
                        # Check the regularized normal equations without fitting again.
                        fitted = math.fsum(
                            x * y for x, y in zip(c[i + 1][1:], weights, strict=True)
                        )
                        self.assertAlmostEqual(
                            fitted + 0.15 * w, c[i + 1][0], places=12
                        )
        base = score.evaluate(controls["base"], development)
        for task, panel in development.items():
            self.assertAlmostEqual(base["by_task"][task]["rmse"], panel["scale"])

    def test_aggregate_score_matches_individual_errors(self):
        # Different sample sizes, native scales and correlated predictors.
        # The last task has negative R², but the three-task mean is positive.
        rows = [(12, 13, -1, -1), (14, 14, 0, 1), (16, 16, 0, -1), (18, 17, 1, 1)]
        weights = {"knee": [0.5, 0], "lung": [0.25, -0.25], "grip": [-0.5, -0.125]}
        panels, expected = {}, {}
        for i, (task, (a, b)) in enumerate(weights.items(), 1):
            samples = rows * i
            scale = 2 * i
            sd = pstdev(y for y, *_ in samples)
            columns = list(
                zip(
                    *[((y - base) / scale, u, v) for y, base, u, v in samples],
                    strict=True,
                )
            )
            panels[task] = {
                "n": len(samples),
                "scale": scale,
                "sd": sd,
                "cross": [
                    [fmean(x * y for x, y in zip(p, q, strict=True)) for q in columns]
                    for p in columns
                ],
            }
            errors = [y - (base + scale * (a * u + b * v)) for y, base, u, v in samples]
            mse = fmean(e * e for e in errors)
            expected[task] = (math.sqrt(mse), 1 - mse / sd**2)
        result = score.evaluate(weights, panels)
        for task, (rmse, r2) in expected.items():
            actual = result["by_task"][task]
            self.assertEqual(actual["n"], panels[task]["n"])
            self.assertEqual(actual["sd"], panels[task]["sd"])
            self.assertAlmostEqual(actual["rmse"], rmse)
            self.assertAlmostEqual(actual["r2"], r2)
        self.assertLess(result["by_task"]["grip"]["r2"], 0)
        self.assertAlmostEqual(result["score"], 16.25)
        poor = score.evaluate({t: [-0.5, -0.5] for t in weights}, panels)
        self.assertEqual(poor["score"], 0)
        self.assertLess(poor["by_task"]["lung"]["r2"], 0)


class FunctionArchiveTests(unittest.TestCase):
    def test_replay(self):
        report, diagnostics = trial.replay(ARCHIVE)
        self.assertTrue(
            same(report, json.loads((ARCHIVE / "results.json").read_bytes()))
        )
        self.assertTrue(
            same(diagnostics, json.loads((ARCHIVE / "diagnostics.json").read_bytes()))
        )
        self.assertEqual(
            trial.markdown(report),
            (ARCHIVE / "LEADERBOARD.md").read_text(encoding="utf-8"),
        )
        roster = json.loads((ARCHIVE / "commitment.json").read_bytes())["roster"]
        self.assertCountEqual(
            [(r["id"], r["model"]) for r in report["entries"] + report["unscored"]],
            roster.items(),
        )
        self.assertCountEqual(
            [(r["id"], r["model"]) for r in report["controls"]], score.CONTROLS.items()
        )
        entries = report["entries"]
        self.assertEqual(entries, sorted(entries, key=lambda r: -r["score"]))
        for row in entries:
            self.assertEqual(
                row["rank"], 1 + sum(r["score"] > row["score"] for r in entries)
            )
        for row in report["controls"] + report["unscored"]:
            self.assertNotIn("rank", row)
        controls = {r["id"]: r["by_task"] for r in report["controls"]}
        wins = {
            task: controls["tissue"][task]["rmse"]
            < min(controls[c][task]["rmse"] for c in ("age", "blood"))
            for task in score.TASKS
        }
        self.assertEqual(diagnostics["tissue_beats_both"], wins)
        self.assertEqual(diagnostics["keep_tissue_modifier"], all(wins.values()))

    def test_replay_rejects_changed_files_and_wrong_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = shutil.copytree(ARCHIVE, Path(tmp) / "archive")
            submissions = root / "submissions"
            entry = next(submissions.glob("*.json"))
            for path in (
                root / "commitment.json",
                root / "packet.json",
                root / "sources.json",
                root / "manifest.json",
                root / "external.json",
                entry,
            ):
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with (
                    self.subTest(name=path.name),
                    self.assertRaisesRegex(ValueError, "Changed study file"),
                ):
                    trial.replay(root)
                path.write_bytes(raw)
            extra = submissions / "extra.json"
            extra.write_text("{}")
            with self.assertRaisesRegex(ValueError, "inventory"):
                trial.replay(root)
            extra.unlink()
            entry.unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                trial.replay(root)
