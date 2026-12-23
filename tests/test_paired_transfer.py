"""Invented records only. Exercise the paired replay without any study inputs."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biotwinbench.challenge import transfer
from biotwinbench.challenge import transfer_engine as engine
from biotwinbench.challenge.twin_v2 import digest, read, serialized
from scripts import build_transfer as builder
from scripts import paired_transfer as paired


def toy():
    import numpy as np

    rng = np.random.default_rng(79)
    packet = {"packet_id": "toy", "panels": {}}
    target, groups = {}, {}
    for n, k in enumerate(engine.PANELS, 5):
        steps = 1 if k == "mobility" else 2
        dev = rng.normal(size=(21, 1 + 4 * steps))
        dev[:, 0] = 1
        packet["panels"][k] = {
            "channels": ["x", "y"],
            "steps": steps,
            "moment": builder.moment(dev.tolist()),
        }
        groups[k] = []
        for _ in range(n):
            history = rng.normal(size=2 * steps).tolist()
            vector = [1] + history
            for _ in range(steps):
                x, y = vector[-2:]
                vector.extend([x + 0.5 * y + 0.01, y - 0.25 * x - 0.02])
            groups[k].append([vector])
        target[k] = {
            "moment": builder.moment([g[0] for g in groups[k]]),
            "scale": [1, 2],
        }
    packet["crypt"], _ = builder.crypt_panel({0: rng.normal(size=(8, 3)).tolist()})
    target["crypt"], groups["crypt"] = builder.crypt_panel(
        {n: rng.normal(size=(n, 3)).tolist() for n in (2, 3, 7)}
    )
    answer = engine.starter(packet)
    for model in answer["models"].values():
        model["level"] = [[0, 0.5], [-0.25, 0]]
    answer.update(telomere=[0.8, -0.1], polymerase=[0.3, 0.2])
    return packet, target, groups, answer


def archive(root):
    packet, target, groups, answer = toy()
    starter = engine.starter(packet)
    raw = serialized(answer)
    (root / "submissions").mkdir()
    (root / "submissions/trial.json").write_bytes(raw)
    manifest = {"files": {"trial": digest(raw), "missing": None, "invalid": "bad"}}
    result, details = transfer.assess(packet, target, answer)
    rows = [
        {"slug": "trial", **result},
        {"slug": "invalid", "score": None},
        {"slug": "missing", "score": None},
    ]
    board = {"packet_id": "toy", "rows": rows}
    (root / "results.json").write_bytes(serialized(board))
    return (packet, starter, {}, manifest, target), (packet, target, groups), details


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Raw replay requires numpy")
class PairedTransferTest(unittest.TestCase):
    def test_whole_record_and_shared_donor_draws(self):
        import numpy as np

        packet, _, groups, answer = toy()
        maps = [
            engine.predictions(packet, answer, control=control)
            for control in ("reference", "ridge", None)
        ]
        samples = paired.resample(groups, maps)
        rng = np.random.default_rng(20261223)
        for k in (*engine.PANELS, "crypt"):
            n = len(groups[k])
            picks = rng.integers(n, size=(2000, n))
            moments = [builder.moment(g) for g in groups[k]]
            for task in ("telomere", "polymerase") if k == "crypt" else (k,):
                # Independently evaluate single-cluster moments for every
                # model and target before applying the same test record draws.
                losses = np.array(
                    [
                        [[engine.mse(m, v) for v in model[task]] for model in maps]
                        for m in moments
                    ]
                )
                np.testing.assert_allclose(samples[task][0], losses.mean(axis=0))
                np.testing.assert_allclose(
                    samples[task][1:], losses[picks].mean(axis=1), atol=1e-11
                )

    @patch.object(paired, "RESAMPLES", 1)
    def test_draw_uses_its_own_persistence_errors(self):
        import numpy as np

        packet, target, groups, answer = toy()
        forecasts = {
            "trial": engine.predictions(packet, answer),
            "reference": engine.predictions(packet, engine.starter(packet)),
        }
        series = paired.series(forecasts, target, groups)
        # Reconstruct one draw as a new held-out cohort, keeping development
        # moments fixed. The archive scorer recomputes persistence on it.
        rng = np.random.default_rng(20261223)
        sampled = {}
        for k in (*engine.PANELS, "crypt"):
            n = len(groups[k])
            moments = [builder.moment(groups[k][i]) for i in rng.integers(n, size=n)]
            sampled[k] = target[k] | {"moment": np.mean(moments, axis=0).tolist()}
        result, details = transfer.assess(packet, sampled, answer)
        expected = [details["unmasked"]["score"], result["score"]]
        np.testing.assert_allclose(series["trial"][1], expected, rtol=0, atol=1.01e-6)
        np.testing.assert_array_equal(series["reference"], 50)

    def test_overall_pairwise_gaps_use_matched_draws(self):
        import numpy as np

        data = np.array([[10, 52], [5, 47], [6, 63]])
        scores = {"a": data, "b": data - [3, 1], "c": data - [2, 1]}
        rows = paired.pairwise([{"slug": s} for s in scores], scores)
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            [(r["first"], r["second"]) for r in rows],
            [("a", "b"), ("a", "c"), ("b", "c")],
        )
        for r, want in zip(rows, [1, 1, 0], strict=True):
            for k in ("delta", "lower", "upper"):
                self.assertEqual(r[k], want)

    def test_paired_percentiles_and_exploratory_rule(self):
        import numpy as np

        gains = np.r_[2.345678, np.linspace(1, 5, 2000)]
        full = np.column_stack((50 + 2 * gains, 50 - gains))
        values = {
            "trial": full,
            ("trial", "off"): np.column_stack((50 + gains, 50 + gains)),
            "local": full - 1,
            "ridge": full + 1,
        }
        row = paired.summarize("trial", values)
        self.assertTrue(row["passes"])
        self.assertEqual(
            row["unmasked"]["off"], {"delta": 2.345678, "lower": 1.1, "upper": 4.9}
        )
        self.assertEqual(row["overall"]["off"]["lower"], -9.8)
        self.assertEqual(row["unmasked"]["ridge"]["delta"], -1)
        for key in ("local", ("trial", "off")):
            for subset in (0, slice(1, 100)):
                tied = full - 1
                tied[subset, 0] = full[subset, 0]
                changed = paired.summarize("trial", values | {key: tied})
                self.assertFalse(changed["passes"])

    def test_direct_and_aggregate_points_and_paired_replay(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            verified, rebuilt, details = archive(root)
            packet, starter, _, _, target = verified
            with (
                patch.object(transfer, "verify", return_value=verified),
                patch.object(builder, "build", return_value=rebuilt),
                patch.object(paired, "ROOT", root),
            ):
                paired.main([temp])
                report = read(root / "paired.json")
                self.assertEqual(report["seed"], 20261223)
                self.assertEqual(report["resamples"], 2000)
                (row,) = report["rows"]
                self.assertEqual(row["slug"], "trial")
                self.assertTrue(row["passes"])
                score = read(root / "results.json")["rows"][0]["score"]
                for label in ("off", "local", "ridge"):
                    if label == "off":
                        control = diag = details["unlinked"]
                    else:
                        control, diag = transfer.assess(packet, target, starter, label)
                    delta = details["unmasked"]["score"] - diag["unmasked"]["score"]
                    self.assertEqual(row["unmasked"][label]["delta"], round(delta, 6))
                    overall = round(score - control["score"], 6)
                    self.assertEqual(row["overall"][label]["delta"], overall)
                paired.main([temp, "--check"])
                (root / "paired.json").write_text("{}")
                with self.assertRaisesRegex(SystemExit, "mismatch"):
                    paired.main([temp, "--check"])
                self.assertEqual(read(root / "paired.json"), {})

    @patch.object(paired, "RESAMPLES", 10)
    def test_rejects_changed_records_results_or_program(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            verified, rebuilt, _ = archive(root)
            with (
                patch.object(transfer, "verify", return_value=verified),
                patch.object(builder, "build", return_value=rebuilt),
            ):
                record = rebuilt[2]["trajectory"][0][0]
                record[-1] += 7
                with self.assertRaisesRegex(ValueError, "Direct and aggregate"):
                    paired.build(root, root)
                record[-1] -= 7
                board = read(root / "results.json")
                board["rows"][0]["score"] += 1
                (root / "results.json").write_bytes(serialized(board))
                with self.assertRaisesRegex(ValueError, "Archived scores"):
                    paired.build(root, root)
                (root / "submissions/trial.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    paired.build(root, root)
