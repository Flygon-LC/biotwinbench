"""Paired replay using invented measurements only."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biotwinbench.challenge import personal
from biotwinbench.challenge import personal_engine as engine
from biotwinbench.challenge.twin_v2 import read, serialized
from scripts import build_personal
from scripts import paired_personal as paired
from scripts.build_transfer import moment


def example():
    import numpy as np

    rng = np.random.default_rng(51)
    packet = {"packet_id": "toy", "panels": {}}
    target, held = {}, {}
    for i, k in enumerate(engine.WEIGHTS):
        block = "original" if k == "physical" else "marker"
        labels = ["level:lean", "demo:age", f"{block}:x", "level:grip"]

        def group(n):
            rows = []
            for a, b, c, d in rng.normal(size=(n, 4)):
                start = (12 + 3 * d, 18 + 4 * a)
                end = (start[0] + 1 + b - c, start[1] + 2 + d + c)
                rows.append(((start[1], 65 + b, c, start[0]), start, end))
            return rows

        packet["panels"][k], target[k], held[k] = build_personal.panel(
            [group(16), group(11 + i)], labels, ["grip", "lean"], ["12wk"]
        )
    answer = engine.starter(packet)
    answer["models"]["trial"][0]["shift"] = 1.5
    ridge = engine.starter(packet)
    for panel in ridge["models"].values():
        for rule in panel:
            rule["penalty"] = [0.1] * 4
    policies = {
        "ridge": (ridge, "full"),
        "alice": (answer, "full"),
        "local": (ridge, "local"),
        "bob": (ridge, "full"),
        "reference": (ridge, "reference"),
    }
    observed = (
        np.asarray(held["physical"])[:, -2:] * packet["panels"]["physical"]["units"]
    )
    projected = {"original": observed, "combined": observed + 2}
    pairs = [(62, 10, 11), (77, 18, 16)]
    return packet, target, held, projected, pairs, policies, ["alice", "bob"]


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Raw replay requires numpy")
class PairedPersonalTest(unittest.TestCase):
    @patch.object(paired, "RESAMPLES", 8)
    def test_independent_replay_of_paired_draws_with_engine(self):
        import numpy as np

        inputs = example()
        packet, target, held, _, _, policies, _ = inputs
        report = paired.report(*inputs)
        rng = np.random.default_rng(20261223)
        draws = [{} for _ in range(8)]
        for k in engine.WEIGHTS:
            records = held[k]
            for sample in draws:
                sample[k] = moment(
                    [records[i] for i in rng.integers(len(records), size=len(records))]
                )
        alice = policies["alice"][0]
        comparators = {
            "local": (alice, "local"),
            "restricted": (alice, "restricted"),
            "ridge": policies["ridge"],
        }
        for label, (control, mode) in comparators.items():
            gaps = []
            for sample in [target, *draws]:
                full = engine.evaluate(packet, alice, sample)["score"]
                other = engine.evaluate(packet, control, sample, mode)["score"]
                gaps.append(full - other)
            row = report["paired"]["alice"][label]
            lo, hi = np.percentile(gaps[1:], [2.5, 97.5])
            np.testing.assert_allclose(
                [row["delta"], row["lower"], row["upper"]],
                [gaps[0], lo, hi],
                rtol=0,
                atol=1.01e-6,
            )
        self.assertEqual(
            report["pairwise"],
            [{"first": "alice", "second": "bob", **report["paired"]["alice"]["ridge"]}],
        )
        for name, row in report["paired"].items():
            self.assertEqual(
                report["passes"][name],
                min(row["local"]["lower"], row["restricted"]["lower"]) > 0,
            )

    def test_shifted_intervals_and_trial_contrast(self):
        import numpy as np

        packet, _, held, _, _, policies, _ = example()
        panel = packet["panels"]["trial"]
        data = np.array(held["trial"])
        rules = policies["alice"][0]["models"]["trial"]
        rows = engine.fit(panel, rules)
        residuals = data @ np.asarray(rows).T
        stats = paired.intervals(panel, rules, rows, residuals)["12wk:grip"]
        scale = panel["units"][0]
        raw_mse, variance = engine.losses(panel["moment"], rows[0])
        self.assertAlmostEqual(raw_mse - variance, 1.5**2)
        radius = 1.28 * raw_mse**0.5
        coverage = np.mean(np.abs(residuals[:, 0]) <= radius)
        self.assertAlmostEqual(stats["coverage"], coverage, places=6)
        self.assertAlmostEqual(stats["mean_width"], 2 * radius * scale, places=6)
        group = paired.trial(panel, data, {"alice": rows})
        obs = (data[:, -2].mean() - panel["moment"][0][-2]) * scale
        pred = obs + residuals[:, 0].mean() * scale
        self.assertAlmostEqual(group["observed"]["12wk:grip"], obs, places=6)
        self.assertAlmostEqual(group["predicted"]["alice"]["12wk:grip"], pred, places=6)

    def test_external_age_grip_only_and_zero_shift(self):
        import numpy as np

        packet, _, _, _, pairs, policies, _ = example()
        panel = packet["panels"]["trial"]
        before = serialized(policies)
        result = paired.external(panel, pairs, policies)
        self.assertEqual(before, serialized(policies))
        self.assertEqual(result["observed_mean"], -0.5)
        self.assertAlmostEqual(
            result["models"]["reference"]["rmse"], 2.5**0.5, places=6
        )
        # Manually select age and grip from development, with a unit penalty.
        m = np.array(panel["moment"])
        keep = [0, 2, 4]
        slopes = np.linalg.solve(
            m[np.ix_(keep, keep)] + np.diag([0, 1, 1]), m[keep, -2]
        )
        x = (np.array(pairs)[:, :2] - np.array(panel["center"])[[1, 3]]) / np.array(
            panel["scale"]
        )[[1, 3]]
        changes = (slopes[0] + x @ slopes[1:]) * panel["units"][0]
        self.assertAlmostEqual(
            result["models"]["alice"]["mean_change"], changes.mean(), places=6
        )
        rmse = np.mean((changes - [1, -2]) ** 2) ** 0.5
        self.assertAlmostEqual(result["models"]["alice"]["rmse"], rmse, places=6)

    def test_full_replay_and_simulator(self):
        report = paired.report(*example())
        serialized(report)
        self.assertEqual(report["resamples"], 2000)
        self.assertEqual(report["seed"], 20261223)
        self.assertEqual(report["simulator"]["reference"]["score"], 50)
        self.assertEqual(report["simulator"]["original"]["score"], 100)
        self.assertEqual(report["simulator"]["combined"]["individual"], 100)
        self.assertEqual(report["simulator"]["combined"]["rmse"], [2, 2])
        for panel in report["drift"]["details"].values():
            self.assertEqual(panel["individual"], 50)
        self.assertEqual(
            set(report["external"]["models"]), {"alice", "bob", "ridge", "reference"}
        )

    def test_reject_zero_variation_and_mismatched_points(self):
        import numpy as np

        with self.assertRaisesRegex(ValueError, "No variation"):
            paired.losses(np.full((7, 2, 3), 0.1))
        inputs = example()
        inputs[2]["lung"][0][-1] += 3
        with (
            patch.object(paired, "RESAMPLES", 2),
            self.assertRaisesRegex(ValueError, "disagree"),
        ):
            paired.report(*inputs)

    @patch.object(paired, "RESAMPLES", 3)
    def test_cli_rebuild_and_check(self):
        packet, target, held, projected, pairs, policies, _ = example()
        manifest = {"files": {"alice": "digest", "bob": "digest", "missing": None}}
        verified = packet, manifest, target, {}
        with (
            TemporaryDirectory() as folder,
            patch.object(personal, "default_root", return_value=Path(folder)),
            patch.object(personal, "verify", return_value=verified),
            patch.object(personal, "programs", return_value=policies),
            patch.object(
                build_personal, "build", return_value=(packet, target, held, projected)
            ) as builder,
            patch.object(paired.personal_external, "load", return_value=pairs),
        ):
            paired.main([folder])
            path = Path(folder) / "paired.json"
            self.assertEqual(set(read(path)["paired"]), {"alice", "bob"})
            self.assertEqual(list(Path(folder).iterdir()), [path])
            paired.main([folder, "--check"])
            path.write_text("{}")
            with self.assertRaisesRegex(SystemExit, "mismatch"):
                paired.main([folder, "--check"])
            self.assertEqual(read(path), {})
            builder.return_value = packet, {}, held, projected
            with self.assertRaisesRegex(ValueError, "frozen"):
                paired.main([folder])
