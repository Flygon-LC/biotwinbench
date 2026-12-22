"""Numerical contracts for the locked fibroblast study and public leaderboard."""

import copy
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean

from biotwinbench import cli
from biotwinbench.challenge import aging_passages as board
from biotwinbench.challenge import passage_program as driver
from biotwinbench.challenge import passage_score as scoring

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "evals" / "aging_passages"


class PassageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.packet = board.public_inputs(ROOT)
        cls.program = board.decode((ROOT / "submissions/opus.json").read_bytes())

    def test_commitment(self):
        for name, fingerprint in self.plan["files"].items():
            self.assertEqual(
                hashlib.sha256((REPO / name).read_bytes()).hexdigest(), fingerprint
            )
        self.assertEqual(self.plan["packet_id"], self.packet["packet_id"])
        self.assertEqual(set(self.packet["early"]), set("ABCDEF"))
        for observations in self.packet["early"].values():
            self.assertEqual(set(map(int, observations)), set(range(14, 23)))

    def test_irregular_features(self):
        rows = {
            str(p): dict.fromkeys(driver.FEATURES, p * 2) for p in (15, 17, 20, 21, 22)
        }
        del rows["21"]["scale"]
        env = driver.inputs(rows, 1)
        self.assertAlmostEqual(env["scale"], (34 + 40 + 44) / 3)
        self.assertEqual(env["avg_scale"], 37)
        self.assertAlmostEqual(env["slope_scale"], 2)
        self.assertNotIn("line", env)
        self.assertNotIn("passage", env)

    def test_invalid_programs(self):
        for block, key, bad in [
            ("initial", "stress", 1),
            ("initial", "arrest", "group.__class__"),
            ("initial", "x", "passage"),
            ("rates", "proof", 1.1),
            ("rates", "lock", 1),
            ("radius", "telomere", -1),
            ("readout", "diameter", "0/0"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                w = copy.deepcopy(self.program)
                w[block][key] = bad
                driver.predict(self.packet, w)

    def test_require_dynamic_readouts(self):
        w = copy.deepcopy(self.program)
        w["readout"]["growth"] = "avg_growth"
        with self.assertRaisesRegex(ValueError, "growth sensitivity"):
            driver.predict(self.packet, w)
        w = copy.deepcopy(self.program)
        for k in ("alignment", "contrast", "scale"):
            w["readout"][k] = k
        with self.assertRaisesRegex(ValueError, "image sensitivity"):
            driver.predict(self.packet, w)

    def test_ledger(self):
        start = {
            "cycling": 0.6,
            "stress": 0.3,
            "arrest": 0.1,
            "tel": 0.9,
            "burden": 0.1,
            "x": 0,
        }
        rates = dict(
            zip(
                driver.RATES,
                [0.2, 0.05, 2, 0.5, 0.25, 0.2, 0.08, 0.1, 0.01, 3],
                strict=True,
            )
        )
        s = driver.advance(start, rates, False)
        for key, v in zip(start, [0.49, 0.32, 0.19, 0.75, 0.85, 3], strict=True):
            self.assertAlmostEqual(s[key], v)
        frozen = driver.advance(start, rates, True)
        for k, value in start.items():
            self.assertEqual(
                frozen[k], value if k in ("cycling", "stress", "arrest") else s[k]
            )

    def test_loss(self):
        self.assertEqual(scoring.loss(0, 0, 2), 0)
        self.assertAlmostEqual(scoring.loss(1, 0, 2), 0.5)
        self.assertAlmostEqual(scoring.loss(1, 1, 2), 0.7 / 3)
        self.assertGreater(scoring.loss(1, 2, 2), scoring.loss(1, 1, 2))
        self.assertAlmostEqual(scoring.loss(2, 1, 2), 2.2 / 3)

    def test_weighting_and_sparse_coverage(self):
        series = {
            line: {str(p): dict.fromkeys(driver.FEATURES, 1) for p in range(23, 33)}
            for line in driver.LINES
        }
        predictions = {
            line: {
                p: {
                    "center": dict.fromkeys(driver.FEATURES, 1),
                    "radius": dict.fromkeys(driver.FEATURES, 0),
                }
                for p in range(23, 33)
            }
            for line in driver.LINES
        }
        for p in range(24, 29):
            del series["A"][str(p)]["telomere"]
        series["A"]["23"]["telomere"] = 3
        predictions["A"][24]["center"]["telomere"] = 100  # no measurement
        values = scoring.score(predictions, series, dict.fromkeys(driver.FEATURES, 1))
        self.assertAlmostEqual(values["by_line"]["A"], 1 / 6)
        self.assertAlmostEqual(values["by_feature"]["telomere"], 1 / 6)
        self.assertAlmostEqual(values["score"], 1 / 36)
        self.assertEqual(len(values["cells"]), 107)

    def test_ties(self):
        rows = [
            {"score": v, "id": k} for k, v in zip("abc", [0.5, 0.2, 0.2], strict=True)
        ]
        board.rank(rows)
        self.assertEqual([r["rank"] for r in rows], [1, 1, 3])

    def test_future_draw(self):
        for stamp in range(1797973300, 1797973361):
            r = scoring.beacon_round(stamp)
            self.assertIn(1595431050 + 30 * (r - 1) - stamp, range(120, 150))

    def test_no_labels_for_trajectory(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("packet.json", "commitment.json", "early_images.json"):
                shutil.copy(ROOT / name, d)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    cli.main(
                        [
                            "aging-passages",
                            "--archive",
                            d,
                            "--trajectory",
                            str(ROOT / "submissions/opus.json"),
                        ]
                    ),
                    0,
                )
            data = json.loads(out.getvalue())
            self.assertEqual(len(data["forecasts"]["A"]["base"]), 10)
            self.assertNotIn("observed", out.getvalue())


class PassageReleaseTests(unittest.TestCase):
    def test_measurement_split(self):
        draw, obs = board.study(ROOT)
        self.assertEqual(draw["round"], scoring.beacon_round(draw["commit_time"]))
        seen = set()
        for phase, n, field in [
            ("early", 53, board.public_inputs(ROOT)[1]["early"]),
            ("late", 58, obs["primary"]),
        ]:
            images = json.loads((ROOT / f"{phase}_images.json").read_bytes())
            self.assertEqual(sum(map(len, images.values())), n)
            for line, rows in images.items():
                for p, image in rows.items():
                    self.assertNotIn(image["sha256"], seen)
                    seen.add(image["sha256"])
                    self.assertEqual(int(p) <= 22, phase == "early")
                    for key in driver.FEATURES[:3]:
                        self.assertEqual(field[line][p][key], image["primary"][key])
                        if phase == "late":
                            self.assertEqual(
                                obs["repeat"][line][p][key], image["repeat"][key]
                            )
        for line, rows in obs["primary"].items():
            for p, row in rows.items():
                for key in driver.FEATURES[3:]:
                    self.assertEqual(row.get(key), obs["repeat"][line][p].get(key))

    def test_replay(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(
                cli.main(["aging-passages", "--archive", str(ROOT), "--check"]), 0
            )
        results = json.loads(out.getvalue())
        self.assertEqual(len(results["entries"]) + len(results["unscored"]), 7)
        self.assertEqual(len(results["controls"]), 2)
        saved = json.loads((ROOT / "predictions.json").read_bytes())
        for row in results["entries"] + results["controls"]:
            primary = saved[row["id"]]["primary"]
            self.assertEqual(len(primary["cells"]), 103)
            self.assertAlmostEqual(row["score"], fmean(primary["by_line"].values()))
            self.assertAlmostEqual(row["score"], fmean(row["by_feature"].values()))

    def test_replay_refuses_changes(self):
        for name in (
            "submissions/opus.json",
            "manifest.json",
            "observations.json",
            "packet.json",
            "draw.json",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                copy_root = shutil.copytree(ROOT, Path(d) / "run")
                with (copy_root / name).open("ab") as fh:
                    fh.write(b" ")
                with self.assertRaisesRegex(ValueError, "Changed study file"):
                    board.replay(copy_root)
