"""CPU smoke tests for optional fictional-system learning baselines.

Torch-backed tests skip when PyTorch is missing. Nothing here is an official
BioTwinBench suite score, clinical advice, or a wet-lab protocol.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "colab" / "learning_baselines.py"


def _load_learning():
    spec = importlib.util.spec_from_file_location("learning_baselines", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {MODULE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["learning_baselines"] = mod
    spec.loader.exec_module(mod)
    return mod


lb = _load_learning()


def _torch_available() -> bool:
    return torch is not None


class TestLearningDocsAndSplits(unittest.TestCase):
    def test_module_and_docs_exist(self) -> None:
        self.assertTrue(MODULE_PATH.is_file())
        self.assertTrue((ROOT / "colab" / "learning_baselines.md").is_file())
        docs = (ROOT / "colab" / "learning_baselines.md").read_text(encoding="utf-8")
        self.assertIn("not official biotwinbench results", docs.lower())
        self.assertIn("AUXILIARY", lb.DISCLAIMER)
        self.assertIn("not clinical advice", lb.DISCLAIMER.lower())
        self.assertFalse(lb.DISCLAIMER.lower().find("cure") >= 0)

    def test_train_holdout_ids_disjoint(self) -> None:
        g_tr, g_ho = lb.make_graph_family(6, 3, 4, seed=3)
        o_tr, o_ho = lb.make_ode_family(6, 3, seed=3)
        v_tr, v_ho = lb.make_multimodal_family(6, 3, 8, 8, seed=3)
        lb.assert_disjoint_split(g_tr, g_ho)
        lb.assert_disjoint_split(o_tr, o_ho)
        lb.assert_disjoint_split(v_tr, v_ho)
        self.assertTrue({s.system_id for s in g_tr}.isdisjoint({s.system_id for s in g_ho}))
        self.assertTrue(all("train" in s.system_id for s in g_tr))
        self.assertTrue(all("hold" in s.system_id for s in g_ho))
        self.assertEqual(len(v_tr[0].image), 8)
        self.assertEqual(len(v_tr[0].image[0]), 8)

    def test_stdlib_baselines_finite(self) -> None:
        g_tr, g_ho = lb.make_graph_family(5, 3, 4, seed=1)
        o_tr, o_ho = lb.make_ode_family(5, 3, seed=1)
        v_tr, v_ho = lb.make_multimodal_family(5, 3, 8, 8, seed=1)
        g = lb.graph_baseline_bundle(g_tr, g_ho, 8)
        o = lb.ode_baseline_bundle(o_tr, o_ho, 8)
        v = lb.vit_baseline_bundle(v_tr, v_ho)
        for bundle in (g, o, v):
            for key, val in bundle.items():
                self.assertTrue(math_isfinite(val), f"{key}={val}")
        self.assertGreaterEqual(g["persist_holdout_mse"], 0.0)
        self.assertGreaterEqual(o["linear_ar_holdout_mse"], 0.0)


def math_isfinite(val: float) -> bool:
    return val == val and val not in (float("inf"), float("-inf"))


class TestLearningBaselinesNoTorchPath(unittest.TestCase):
    def test_baselines_task_runs_without_requiring_cuda(self) -> None:
        report = lb.run_diagnostics({**lb.SMOKE, "seed": 2, "epochs": 1}, tasks=["baselines"])
        self.assertFalse(report["official_biotwinbench_result"])
        self.assertFalse(report["clinical_advice"])
        self.assertFalse(report["wet_lab"])
        self.assertEqual(report["systems"], "fictional_mathematical")
        self.assertIn("simple_baselines", report["tasks"])
        self.assertNotIn("graph_mpnn", report["tasks"])


@unittest.skipUnless(_torch_available(), "PyTorch not installed; learning baselines are optional")
class TestTorchLearningSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert torch is not None
        torch.set_num_threads(1)
        cls.cfg = {
            **lb.SMOKE,
            "seed": 0,
            "epochs": 2,
            "device": "cpu",
            "threads": 1,
            "n_train": 6,
            "n_hold": 3,
        }

    def test_full_smoke_finite_and_auxiliary(self) -> None:
        report = lb.run_diagnostics(self.cfg, tasks=["all"])
        self.assertFalse(report["official_biotwinbench_result"])
        self.assertEqual(report["track"], "auxiliary_diagnostic")
        self.assertIn("do not compare", report["note"].lower())
        g = report["tasks"]["graph_mpnn"]
        n = report["tasks"]["neural_ode"]
        u = report["tasks"]["uncertainty"]
        v = report["tasks"]["vit_multimodal"]
        for val in (g["train_mse"], g["holdout_mse"], n["holdout_mse"], v["holdout_mse"], u["ensemble_holdout_mse"]):
            self.assertTrue(math_isfinite(val))
            self.assertGreaterEqual(val, 0.0)
        self.assertGreater(g["message_passing_adj_sensitivity"], 0.0)
        self.assertGreater(u["ensemble_mean_std"], 0.0)
        self.assertGreater(u["bayes_mean_pred_std"], 0.0)
        self.assertGreaterEqual(u["ensemble_size"], 2)
        self.assertGreaterEqual(v["fusion_feature_rank"], 1)
        self.assertLess(g["params"], 5000)
        self.assertLess(n["params"], 5000)
        tr = set(report["split"]["graph"]["train_ids"])
        ho = set(report["split"]["graph"]["holdout_ids"])
        self.assertTrue(tr.isdisjoint(ho))

    def test_cli_smoke_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "diag.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(MODULE_PATH),
                    "--task",
                    "smoke",
                    "--device",
                    "cpu",
                    "--threads",
                    "1",
                    "--epochs",
                    "1",
                    "--n-train",
                    "4",
                    "--n-hold",
                    "2",
                    "--quiet",
                    "--json-out",
                    str(out),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(payload["official_biotwinbench_result"])
            self.assertIn("graph_mpnn", payload["tasks"])
            self.assertIn("neural_ode", payload["tasks"])
            self.assertIn("uncertainty", payload["tasks"])
            self.assertIn("vit_multimodal", payload["tasks"])


if __name__ == "__main__":
    unittest.main()
