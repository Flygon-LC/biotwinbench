import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Discovery compute requires NumPy") from exc

from colab import discovery_compute as discovery


class DiscoveryComputeTests(unittest.TestCase):
    config = discovery.Config(population=27, chunk_size=7, rollouts=5, steps=8)

    def test_model_pairs_rollouts_and_has_organ_tradeoffs(self):
        noise = np.random.default_rng(515).standard_normal((12, 6, 10), dtype=np.float32)
        cpu = discovery.Backend("numpy")
        zero = discovery.simulate_chunk(noise, replace(self.config, intensity=0), cpu)
        for name in ("delta", "rollout_sd", "worse_rollouts", "organ_delta"):
            np.testing.assert_array_equal(zero[name], 0)
        rows = discovery.simulate_chunk(noise, self.config, cpu)
        self.assertEqual(rows["organ_delta"].shape, (12, 10))
        self.assertTrue(np.all(rows["organ_delta"][:, 0] > 0))
        self.assertTrue(np.all(rows["organ_delta"][:, 3] < 0))
        np.testing.assert_allclose(rows["delta"], rows["organ_delta"].mean(1), atol=1e-7)

    def test_resume_matches_uninterrupted_run_exactly(self):
        expected = discovery.run(self.config, backend="numpy")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "mounted-drive" / "state.json"
            partial = discovery.run(self.config, backend="numpy", checkpoint=checkpoint, max_chunks=2)
            self.assertEqual(partial["members"], 14)
            self.assertFalse(partial["complete"])
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                discovery.run(replace(self.config, seed=8), backend="numpy", checkpoint=checkpoint)
            for _ in range(2):
                actual = discovery.run(self.config, backend="numpy", checkpoint=checkpoint)
                self.assertEqual(actual, expected)
            state = json.loads(checkpoint.read_text())
            self.assertEqual(state["next_member"], 27)
            self.assertEqual(sum(state["stats"]["histogram"]), 27)

    def test_retry_after_failed_write(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "state.json"
            with patch.object(discovery.MemberOutput, "write", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    discovery.run(self.config, backend="numpy", checkpoint=checkpoint)
            self.assertEqual(json.loads(checkpoint.read_text())["next_member"], 0)
            actual = discovery.run(self.config, backend="numpy", checkpoint=checkpoint)
        self.assertEqual(actual, discovery.run(self.config, backend="numpy"))

    def test_chunk_size_preserves_inputs_and_metrics(self):
        expected = discovery.run(self.config, backend="numpy")
        actual = discovery.run(replace(self.config, chunk_size=13), backend="numpy")
        for key in (
            "delta_mean",
            "delta_mc_se",
            "mean_within_member_rollout_sd",
            "delta_p05_approx",
            "delta_lower_5pct_mean_approx",
        ):
            self.assertAlmostEqual(actual[key], expected[key], places=12)
        self.assertEqual(actual["organ_delta_mean"], expected["organ_delta_mean"])

    def test_tail_summary(self):
        state = {"next_member": 100, "stats": discovery._empty_stats()}
        delta = np.r_[np.full(5, -0.1234), np.full(95, 0.2345)]
        discovery._accumulate(
            state["stats"],
            {
                "control": np.zeros(100),
                "candidate": np.zeros(100),
                "delta": delta,
                "rollout_sd": np.zeros(100),
                "worse_rollouts": np.zeros(100),
                "organ_delta": np.zeros((100, 10)),
            },
        )
        report = discovery._report(state, replace(self.config, population=100))
        self.assertAlmostEqual(report["delta_mean"], delta.mean())
        self.assertAlmostEqual(report["delta_mc_se"], delta.std(ddof=1) / 10)
        self.assertAlmostEqual(report["delta_p05_approx"], -0.1235)
        self.assertAlmostEqual(report["delta_lower_5pct_mean_approx"], -0.1235)

    def test_cpu_auto_and_config_validation(self):
        self.assertEqual(discovery.Backend("auto", "cpu").name, "numpy")
        for changes in (
            {"chunk_size": 0},
            {"rollouts": 0},
            {"seed": -1},
            {"steps": 1.5},
            {"dt": float("nan")},
            {"intensity": 2},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)
        with self.assertRaisesRegex(RuntimeError, "CUDA requires"):
            discovery.Backend("numpy", "cuda")

    def _compare_backend(self, backend):
        config = replace(self.config, steps=24)
        noise = np.random.default_rng(18).standard_normal((39, 6, 10), dtype=np.float32)
        expected = discovery.simulate_chunk(noise, config, discovery.Backend("numpy"))
        actual = discovery.simulate_chunk(noise, config, backend)
        for key in expected:
            with self.subTest(column=key):
                if key == "worse_rollouts":
                    np.testing.assert_array_equal(actual[key], expected[key])
                else:
                    np.testing.assert_allclose(actual[key], expected[key], rtol=2e-5, atol=3e-7)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_torch_cpu(self):
        self._compare_backend(discovery.Backend("torch", "cpu"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_torch_cuda(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        self._compare_backend(discovery.Backend("torch", "cuda"))
        options = {"backend": "torch", "device": "cuda"}
        expected = discovery.run(self.config, **options)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "state.json"
            discovery.run(self.config, checkpoint=checkpoint, max_chunks=2, **options)
            self.assertEqual(discovery.run(self.config, checkpoint=checkpoint, **options), expected)

    @unittest.skipUnless(importlib.util.find_spec("cupy"), "CuPy is optional")
    def test_cupy(self):
        import cupy

        try:
            gpu_count = cupy.cuda.runtime.getDeviceCount()
        except cupy.cuda.runtime.CUDARuntimeError as exc:
            self.skipTest(f"CUDA is unavailable: {exc}")
        if not gpu_count:
            self.skipTest("CUDA is unavailable")
        self._compare_backend(discovery.Backend("cupy"))

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "PyArrow is optional")
    def test_parquet_resume(self):
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = {"checkpoint": root / "state.json", "parquet_dir": root / "parquet"}
            self._check_output_resume(options, root / "parquet", "*.parquet")
            table = pq.read_table(root / "parquet")
            np.testing.assert_array_equal(table["member_id"].to_numpy(), np.arange(27))
            self.assertIn("delta_cardiac", table.column_names)

    @unittest.skipUnless(importlib.util.find_spec("zarr"), "Zarr is optional")
    def test_zarr_resume(self):
        import zarr

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = {"checkpoint": root / "state.json", "zarr_dir": root / "zarr"}
            self._check_output_resume(options, root / "zarr", "*.zarr")
            parts = sorted((root / "zarr").glob("*.zarr"))
            groups = [zarr.open_group(str(part), mode="r") for part in parts]
            np.testing.assert_array_equal(
                np.concatenate([group["member_id"][:] for group in groups]), np.arange(27)
            )
            self.assertIn("delta_renal", groups[-1])

    def _check_output_resume(self, options, output, pattern):
        discovery.run(self.config, backend="numpy", max_chunks=1, **options)
        self.assertEqual(len(list(output.glob(pattern))), 1)
        write = discovery.MemberOutput.write

        def fail_after_write(writer, start, stop, rows):
            write(writer, start, stop, rows)
            raise OSError("simulated interruption before checkpoint")

        with patch.object(discovery.MemberOutput, "write", fail_after_write):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                discovery.run(self.config, backend="numpy", **options)
        self.assertEqual(len(list(output.glob(pattern))), 2)
        self.assertEqual(json.loads(options["checkpoint"].read_text())["next_member"], 7)

        expected = discovery.run(self.config, backend="numpy")
        actual = discovery.run(self.config, backend="numpy", **options)
        self.assertEqual(actual, expected)
        self.assertEqual(len(list(output.glob(pattern))), 4)
