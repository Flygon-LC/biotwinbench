"""Synthetic checks for assay specificity, cross-fitting and family transport."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import expit

from biotwinbench.simulators import telomere_followthrough as sim
from studies.telomere.followthrough import (
    audit,
    balance,
    demo,
    evaluate,
    family,
    pairs,
    sources,
)


class FollowThrough(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(85)
        self.a = self.rng.normal(36, 8, (100, 1))
        self.d = self.rng.normal(size=(100, 3))
        self.tr = np.arange(80)
        self.te = np.arange(80, 100)

    def test_midties(self):
        z = sim.normal(np.array([1.0, 1.0, 0.0, 3.0, 900]), np.arange(4))
        self.assertEqual(z[0], z[1])
        self.assertAlmostEqual(z[0], 0.0)
        self.assertEqual(z[4], z[3])

    def test_hidden_child_not_in_native_prediction(self):
        p = sim.native_predictions(self.a, self.d, self.tr, 0.37)
        self.d[self.te, 0] = 1e8
        assert_allclose(sim.native_predictions(self.a, self.d, self.tr, 0.37), p)

    def test_no_paternal_effect_on_maternal_fit(self):
        p = sim.native_predictions(self.a, self.d, self.tr, 0.4)
        self.d[:, 2] *= -5
        assert_allclose(
            sim.native_predictions(self.a, self.d, self.tr, 0.4)[:, :4], p[:, :4]
        )

    def test_rank_preservation(self):
        x = family.fit((self.a, self.d), self.tr, False)
        self.assertAlmostEqual(x, family.fit((self.a, np.exp(self.d)), self.tr, False))

    def test_full_solver(self):
        target = (self.a, self.d)
        src = (self.a[:50], self.d[:50])
        for raw in (True, False):
            b = family.fit(src, np.arange(50), raw)
            out = [
                family.score(target, np.arange(100), raw, b, 473810 + j)[0]
                for j in range(10)
            ]
            assert_allclose(
                np.mean(out, (0, 1))[:2], audit.estimate(src, target, raw)[:2]
            )

    def test_no_crossover_when_references_match(self):
        c = self.rng.normal(size=(100, 4))
        c[:, 3] = c[:, 1]
        x = balance.compare(self.a[:, 0], c, 0.15)
        assert_allclose(x["fixed"]["match_vs_opposite"], 0, atol=1e-10)

    def test_raw_crossover_identity(self):
        c = self.rng.normal(size=(100, 4))
        x = balance.compare(self.a[:, 0], c, 0.21, True)
        self.assertGreater(x["fixed_loss_delta"], 0)
        self.assertAlmostEqual(
            balance.compare(self.a[:, 0], c, -0.21)["fixed_loss_delta"],
            -balance.compare(self.a[:, 0], c, 0.21)["fixed_loss_delta"],
        )

    def test_fold_grouping(self):
        indices = self.rng.integers(100, size=100)
        groups = pairs.folds(100, 99)[indices]
        for j in range(5):
            self.assertFalse(set(indices[groups == j]) & set(indices[groups != j]))

    def test_withheld_reading_not_used_as_predictor(self):
        x = self.rng.normal(size=(100, 4))
        f = pairs.folds(100, 37)
        before = pairs.errors(self.a[:, 0], x, np.arange(100), f, [0.15, 0.1])
        x[f == 0, 0] = 1e8
        after = pairs.errors(self.a[:, 0], x, np.arange(100), f, [0.15, 0.1])
        # All models are evaluated on a hidden target, with no change to its training transform.
        self.assertGreater(np.max(abs(after[f == 0, :, 0] - before[f == 0, :, 0])), 0)
        assert_allclose(after[f == 0, 0, 2], before[f == 0, 0, 2])

    def test_logistic_first_order_conditions(self):
        y = (self.a.ravel() > 37).astype(float)
        z = (self.d - self.d[self.tr].mean(0)) / self.d[self.tr].std(0)
        z = np.c_[np.ones(len(z)), z]
        p = sim.predict(self.d, y, self.tr, self.te, True)
        for j, lam in enumerate(sim.GRID):
            w = np.linalg.lstsq(
                z[self.te], np.log(p[:, j] / (1 - p[:, j])), rcond=None
            )[0]
            grad = z[self.tr].T @ (expit(z[self.tr] @ w) - y[self.tr]) / len(self.tr)
            assert_allclose(grad + lam * np.r_[0, w[1:]], 0, atol=1e-8)

    def test_no_label_in_fit(self):
        y = self.a.ravel()
        p = sim.predict(self.d, y, self.tr, self.te, False)
        y[self.te] += 99
        assert_allclose(sim.predict(self.d, y, self.tr, self.te, False), p)

    def test_controls_comparable(self):
        d = {"base": self.a, "t": self.d[:, 0], "m": self.d[:, 1]}
        f = sim.features(d, self.tr, 0.15)
        assert_allclose(f["both"], f["linked"][:, :3])
        assert_allclose(f["quadratic"][:, :4], f["linked"][:, :4])
        self.assertFalse(any(np.isnan(x).any() for x in f.values()))

    def test_input_pin(self):
        with TemporaryDirectory() as t:
            folder = Path(t)
            (folder / sources.DATA["it"][0]).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                sources.read(folder, "it")

    def test_preserve_failures(self):
        r = json.loads((evaluate.ROOT / "family.json").read_text())
        self.assertLess(r["cn"]["raw"]["imported_vs"]["age"][0], 0)
        self.assertLess(r["us"]["rank"]["imported_vs"]["age"][1], 0)
        for v in r.values():
            self.assertLess(v["rank"]["imported_vs"]["local"][1], 0)
            self.assertGreater(v["rank"]["imported_vs"]["local"][2], 0)

    def test_demo(self):
        h = demo.render()
        self.assertNotIn("%%", h)
        self.assertIn("prefers-reduced-motion", h)
        self.assertEqual(h, (evaluate.ROOT / "demo.html").read_text())

    def test_plans(self):
        for name, digest in LOCKS.items():
            self.assertEqual(
                hashlib.sha256((evaluate.ROOT / name).read_bytes()).hexdigest(), digest
            )


LOCKS = {
    "CROSS.md": "ad45a2bdcd07b5ad3091771eaadf665f726b6f8f7e869ea4ff5b7c13e5e525a3",
    "FAMILY.md": "e4a14e658483fc90e3531613bf6756cedd82114f28b5ea12a6e3e95a5e1e6ae8",
    "PLAN.md": "5fdf1bed35721b66a9e8323a218006b1249ac2b4ba17e8bc272b367ffe9cca28",
    "PAIRS.md": "d2ad01bb215a0ea80e84d51f45816135392c5b3ded1155782ab28444d54ea17c",
    "UNITS.md": "da2013520a7718486c14c5833d5b1c4de562d94c146ac3703231cd5dc55e2ad1",
}
