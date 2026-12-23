"""Synthetic checks for the optional held-out participant bootstrap."""

import importlib.util
import unittest
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biotwinbench.challenge import linked_engine as engine
from biotwinbench.challenge.twin_v2 import digest, draw_seed, serialized
from scripts import build_linked_panel as builder
from scripts import paired_linked as paired


def toy():
    panels, data = {}, {}
    for name, binary, count in (("status", True, 30), ("function", False, 45)):
        panels[name] = {
            "clinical": ["a", "b", "age"],
            "extra": ["marker"],
            "count": count,
            "binary": binary,
            "targets": ["flag"] if binary else ["first", "second"],
        }
        rows = []
        for i in range(count):
            a, b, marker = i % 8, i % 3, i % 7
            y = [int(marker > 4)] if binary else [a - marker + i % 4, b + 20 * (i % 5)]
            rows.append((str(i), [a, b, 45 + i], [marker], y))
        data[name] = rows
    return {"packet_id": "toy", "panels": panels}, data


def answer(packet, **edits):
    return {
        "packet_id": packet["packet_id"],
        "hypothesis": "Test",
        "rules": {name: engine.DEFAULT | edits for name in packet["panels"]},
    }


def archive(root):
    packet, data = toy()
    starter = answer(packet)
    policy = answer(
        packet, penalty="0.1 + 0.02*p", prior="0.2*own", retain="1 - 0.1*extra"
    )
    files = {"toy": digest(serialized(policy)), "missing": None}
    moments = {
        name: builder.aggregate(data[name], name, draw_seed(files), panel)
        for name, panel in packet["panels"].items()
    }

    def scores(model, include):
        rules = engine.compile_policy(packet, model)
        return engine.score(packet, moments, rules, include)[:2]

    full, parts = scores(policy, True)
    clinical, without = scores(policy, False)
    results = {
        "rows": [
            {
                "slug": "toy",
                "followup": full,
                "clinical": clinical,
                "parts": parts,
                "without": without,
            },
            {"slug": "missing", "followup": None},
        ],
        "controls": [],
    }
    for label, include in (("ridge", True), ("clinical", False)):
        value, parts = scores(starter, include)
        results["controls"].append({"slug": label, "followup": value, "parts": parts})
    (root / "submissions").mkdir()
    for name, value in [
        ("packet", packet),
        ("starter", starter),
        ("submissions/toy", policy),
        ("manifest", {"files": files}),
        ("results", results),
    ]:
        (root / f"{name}.json").write_bytes(serialized(value))
    return data, results


@unittest.skipUnless(
    importlib.util.find_spec("numpy"), "Optional raw replay requires numpy"
)
class PairedTest(unittest.TestCase):
    def test_fixed_mean_predictions_restore_original_target_scale(self):
        import numpy as np

        packet, data = toy()
        policy = engine.compile_policy(packet, answer(packet, retain=0))
        for name, panel in packet["panels"].items():
            rows = data[name]
            actual = paired.losses(rows, name, panel, "seed", [policy])
            for train, held in builder.split(rows, name, "seed"):
                for j in range(len(panel["targets"])):
                    values = [
                        y[j] if panel["binary"] else y[j] - clinical[j]
                        for _, clinical, _, y in rows
                    ]
                    mean = fmean(values[i] for i in train)
                    expected = [(values[i] - mean) ** 2 for i in held]
                    for mode in (0, 1):
                        np.testing.assert_allclose(
                            actual[held, 0, mode, j], expected, atol=1e-12
                        )

    def test_same_draw_across_models_reference_and_outcomes(self):
        import numpy as np

        errors = np.random.default_rng(8).uniform(0.1, 10, (7, 3, 2, 4))
        draws = 137  # More than one batch, with an incomplete final batch.
        actual = paired.resample(errors, np.random.default_rng(100), draws)
        indices = np.random.default_rng(100).integers(7, size=(draws, 7))
        expected = np.zeros_like(actual)
        for b, sampled in enumerate(indices):
            for j in range(4):
                ref = sum(errors[i, 0, 1, j] for i in sampled)
                for m in range(3):
                    for mode in (0, 1):
                        value = sum(errors[i, m, mode, j] for i in sampled)
                        expected[b, m, mode] += 25 * ref / (ref + value)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(actual[:, 0, 1], 50)

    def test_interval_uses_paired_differences_after_equal_panel_weighting(self):
        import numpy as np

        with TemporaryDirectory() as temp:
            root = Path(temp)
            data, _ = archive(root)
            # Opposite slopes in two differently sized panels. Their pointwise
            # mean gain stays fixed even though each panel has a wide interval.
            step = np.linspace(0, 10, paired.RESAMPLES)
            first = np.full((paired.RESAMPLES, 2, 2), 50.0)
            second = first.copy()
            first[:, 1, 0] += step
            second[:, 1, 0] += 4 - step
            first[:, 0, 0] += step
            second[:, 0, 0] += step
            with (
                patch.object(builder.sources, "load", return_value=data),
                patch.object(builder.walk, "load", return_value={}),
                patch.object(paired, "resample", side_effect=[first, second]),
            ):
                ridge, trial = paired.build(root, root)["rows"]
            self.assertEqual((ridge["lower"], ridge["upper"]), (0.25, 9.75))
            self.assertEqual((trial["lower"], trial["upper"]), (2.0, 2.0))

    def test_replay_matches_scorer_and_detects_archive_drift(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data, results = archive(root)
            with (
                patch.object(builder.sources, "load", return_value=data),
                patch.object(builder.walk, "load", return_value={}),
            ):
                report = paired.build(root, root)
                self.assertEqual(report, paired.build(root, root))
                self.assertEqual(
                    (report["seed"], report["resamples"]), (20261223, 2000)
                )
                ridge, trial = report["rows"]
                self.assertEqual((ridge["slug"], ridge["clinical"]), ("ridge", 50))
                self.assertEqual(trial["followup"], results["rows"][0]["followup"])
                self.assertEqual(trial["clinical"], results["rows"][0]["clinical"])
                self.assertEqual(
                    trial["delta"], round(trial["followup"] - trial["clinical"], 6)
                )
                self.assertLess(trial["lower"], trial["upper"])
                self.assertEqual(
                    set(trial),
                    {"slug", "followup", "clinical", "delta", "lower", "upper"},
                )

                for field in ("followup", "clinical"):
                    results["rows"][0][field] += 0.01
                    (root / "results.json").write_bytes(serialized(results))
                    with self.assertRaisesRegex(ValueError, "disagree"):
                        paired.build(root, root)
                    results["rows"][0][field] -= 0.01
                (root / "submissions/toy.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    paired.build(root, root)


if __name__ == "__main__":
    unittest.main()
