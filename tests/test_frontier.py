"""Frontier transfer invariants, controls and closed-panel replay."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from biotwinbench.discovery import frontier as f
from biotwinbench.discovery import frontier_contrast as contrast


class FrontierTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"

    def test_contrast_recovery_without_seed_and_antisymmetry(self):
        for seed in (0, 4, 12):
            public, truth = contrast.make(seed)
            x = public["test"]["shift"][0]
            public["test"]["shift"][1] = x[6:] + x[:6]
            truth["shift"][1] = -truth["shift"][0]
            with patch.object(contrast, "make", side_effect=AssertionError):
                fit = contrast.reference(public)
            self.assertAlmostEqual(fit["shift"][0], -fit["shift"][1])
            controls = f._losses(truth, f.controls(public))
            self.assertTrue(f._world_score(truth, controls, fit)["passed"])

    def test_need_both_domains_and_no_free_points(self):
        truth = {d: [0.0] * 48 for d in f.DOMAINS}
        losses = {d: dict(mean=1.0, ridge=2.0) for d in f.DOMAINS}
        good = {d: [0.75] * 48 for d in f.DOMAINS}
        self.assertTrue(f._world_score(truth, losses, good)["passed"])
        poor = dict(shift=[0.0] * 48, reversal=[1.25] * 48)
        r = f._world_score(truth, losses, poor)
        self.assertFalse(r["passed"])
        self.assertAlmostEqual(r["worst_skill"], -0.25)
        for x in (True, 1e10, float("nan"), float("inf"), "0", None):
            self.assertFalse(f._valid(dict(good, shift=[x] * 48)))
        self.assertFalse(f._valid(dict(good, shift=[0] * 47)))
        with self.assertRaisesRegex(ValueError, "Saturated"):
            f._world_score(truth, dict(losses, shift={"mean": 0}), good)

    def test_packet_binding_and_preflight(self):
        for roster in (["../escape"], ["a", "a"], []):
            with self.assertRaises(ValueError):
                f.new(self.root, roster)
        info = f.new(self.root, ["a", "b"])
        public = f.read(self.root / "public.json")
        self.assertEqual(info["mode"], "blind")
        self.assertEqual(set(public["worlds"]), set(f.WORLD_IDS))
        for world in public["worlds"].values():
            self.assertEqual(set(world), {"description", "train", "test"})
            self.assertEqual([len(x) for x in world["test"].values()], [48] * 2)
        partial = dict(packet_id=info["packet_id"], predictions={"memory-2": {"shift": []}})
        check = f.preflight(public, partial)
        self.assertEqual(len(check["missing"]), 19)
        self.assertEqual(check["malformed"], ["memory-2"])
        self.assertFalse(check["ready"])
        with self.assertRaises(ValueError):
            f.preflight(public, dict(partial, packet_id="wrong"))
        with self.assertRaises(ValueError):
            f.preflight(public, dict(partial, predictions={"new": 1}))
        f.write(self.root / "inbox/a.json", partial)
        seal = self.root / "private/committed.json"
        with self.assertRaisesRegex(ValueError, "All registered"):
            f.grade(self.root)
        self.assertFalse(seal.exists())
        f.write(self.root / "inbox/b.json", partial)
        with patch.object(f, "_evaluate", side_effect=RuntimeError("simulated interruption")):
            with self.assertRaises(RuntimeError):
                f.grade(self.root)
        self.assertTrue(seal.is_file())
        path = self.root / "inbox/a.json"
        path.write_bytes(f.encode(dict(partial, predictions={})))
        with self.assertRaisesRegex(ValueError, "already frozen"):
            f.grade(self.root)
        path.write_bytes(f.encode(partial))
        public["worlds"]["memory-1"]["train"][0][1] += 1
        (self.root / "public.json").write_bytes(f.encode(public))
        with self.assertRaisesRegex(ValueError, "changed public"):
            f.grade(self.root)

    def test_practice_and_cold_archive(self):
        info = f.new(self.root, ["alpha"], seed=13)
        self.assertEqual(info["mode"], "practice")
        key = f.read(self.root / "private/key.json")
        path = self.root / "inbox/alpha.json"
        f.write(path, dict(packet_id=info["packet_id"], predictions=key["targets"]))
        archive = self.root.parent / "archive"
        results = f.retire(self.root, archive)
        self.assertEqual(results["models"]["alpha"]["passed"], 20)
        self.assertEqual(f.replay(archive), results)
        self.assertFalse((self.root / "private/committed.json").exists())
        path.write_bytes(f.encode(dict(packet_id=info["packet_id"], predictions={})))
        partial = f.grade(self.root)["models"]["alpha"]
        self.assertEqual(partial["issued"], 20)
        self.assertEqual(partial["passed"], 0)
        self.assertIsNone(partial["median_worst_skill"])
        key["targets"]["memory-1"]["shift"][0] += 1
        (self.root / "private/key.json").write_bytes(f.encode(key))
        with self.assertRaisesRegex(ValueError, "changed private"):
            f.grade(self.root)
        results["models"]["alpha"]["passed"] = 19
        (archive / "results.json").write_bytes(f.encode(results))
        with self.assertRaisesRegex(ValueError, "Changed frontier"):
            f.replay(archive)
