"""Synthetic checks of paired assay transfer and report integrity."""

import hashlib
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from biotwinbench.simulators import telomere_replicate as model
from studies.telomere.replicate import demo, evaluate, sources


class Transfer(unittest.TestCase):
    def setUp(self):
        self.g = np.repeat([0, 1, 2], [5, 8, 17])
        self.rng = np.random.default_rng(36)
        self.d = {"g": self.g, "cov": self.rng.normal(size=(30, 8))}
        self.d.update(
            {
                k: self.rng.uniform(1, 10, 30)
                for k in ("blood", "tumor", "xblood", "xtumor")
            }
        )

    def test_ties_missing(self):
        assert_allclose(
            model.relative([0, 0, 1, np.nan, 7], np.array([0, 0, 0, 0, 1])),
            np.sqrt(12) * np.array([-1 / 6, -1 / 6, 1 / 3, 0, 0]),
        )

    def test_batch_scale(self):
        for k in ("blood", "tumor", "xblood", "xtumor"):
            assert_allclose(
                model.target(self.d, k),
                model.relative(self.d[k] ** 2 + 100 * self.g, self.g),
            )

    def test_invalid_feature(self):
        for cols in (("tumor",), ("blood", "blood")):
            with self.assertRaises(ValueError):
                model.design(self.d, extra=cols)
        with self.assertRaises(ValueError):
            model.design(dict(self.d, cov=np.ones((30, 7))))

    def test_swapping_only_last_column(self):
        a, b = [model.design(self.d, extra=[k]) for k in ("blood", "xblood")]
        assert_allclose(a[:, :-1], b[:, :-1])
        self.assertFalse(np.array_equal(a, b))
        for i in model.split(self.g):
            assert_allclose(a[i].mean(0), 0, atol=1e-14)

    def test_missing_target(self):
        self.d["tumor"][0] = np.nan
        with self.assertRaises(ValueError):
            model.target(self.d, "tumor")

    def test_only_exome(self):
        reduced = {k: v for k, v in self.d.items() if k not in ("tumor", "blood")}
        for key in ["context", "single", "pair", "contrast", "normalized", "alone"]:
            assert_allclose(
                model.exome_design(self.d, key), model.exome_design(reduced, key)
            )

    def test_paired_inputs(self):
        reduced = {k: v for k, v in self.d.items() if k not in ("tumor", "xtumor")}
        for key in ("mean", "difference", "raw", "same", "cross", "alone"):
            assert_allclose(
                model.paired_design(self.d, key), model.paired_design(reduced, key)
            )
        with self.assertRaises(ValueError):
            model.paired_design(self.d, "alone", True)

    def test_contrast(self):
        a, b = self.d["blood"], self.d["tumor"]
        for bad in [0, -1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                model.measured_contrast(np.full_like(a, bad), b, self.g)
        assert_allclose(
            model.measured_contrast(a, b, self.g), model.relative(a / b, self.g)
        )

    def test_solve_unequal_groups(self):
        x = model.design(self.d)
        y = model.target(self.d, "tumor")
        m = model.moments(x, y, self.g)
        weights = np.sqrt(np.array([1 / (3 * np.sum(self.g == k)) for k in self.g]))
        z = weights[:, None] * x
        scale = np.linalg.norm(z, axis=0)
        aug = np.vstack([z, np.diag(scale * np.sqrt(0.1))])
        expected = np.linalg.lstsq(
            aug, np.r_[weights * y, np.zeros(len(scale))], rcond=None
        )[0]
        assert_allclose(model.solve(m.mean(0)), expected, atol=1e-12)
        assert_allclose(model.solve(m), np.stack([model.solve(v) for v in m]))

    def test_zero_feature(self):
        self.d["cov"][:, 1] = 0
        x = model.design(self.d)
        self.assertEqual(
            model.solve(model.moments(x, self.d["tumor"], self.g).mean(0))[1], 0
        )

    def test_no_loading(self):
        x = self.d["cov"][:, :4]
        z = x[:3].copy()
        out = model.donor_readout(x, self.d["tumor"], self.g, z, 0)
        for key in ["age", "tumor"]:
            assert_allclose(out[key], out[key + "Plus"])
        z[:, 3] += 10
        other = model.donor_readout(x, self.d["tumor"], self.g, z, 0.2)
        assert_allclose(other["tumor"], out["tumor"])
        assert_allclose(other["fixed"], other["tumorPlus"])

    def test_resample_diseases(self):
        d = {"g": self.g, "site": np.where(self.g == 0, 0, 1)}
        w = evaluate.bootstrap(d, self.rng, 100)
        assert_allclose(w.sum(1), 1)
        assert_allclose(w[:, 1], w[:, 2])
        self.assertTrue((w[:, 0] == 0).any())

    def test_gain_direction(self):
        assert_allclose(evaluate.gain(np.array([[10, 12], [10, 8]])), [-20, 20])

    def test_pair_checks(self):
        row = (
            "person",
            "type",
            "batch",
            "T-B",
            None,
            None,
            "G",
            "one",
            "a",
            "b",
            2,
            "X",
            "two",
            "c",
            "d",
            3,
        )
        m = {
            k: ("person", "batch", "type", t, mode, site, v)
            for k, t, mode, site, v in [
                ("a", "T", "G", "one", 2),
                ("b", "B", "G", "one", 1),
                ("c", "T", "X", "two", 6),
                ("d", "B", "X", "two", 2),
            ]
        }
        self.assertEqual(sources.match(row, m), [2, 1, 6, 2])
        for idx, value in [(0, "other"), (3, "B"), (5, "other"), (6, 3)]:
            bad = list(m["a"])
            bad[idx] = value
            with self.assertRaises(ValueError):
                sources.match(row, dict(m, a=tuple(bad)))

    def test_plan_and_demo(self):
        folder = evaluate.HERE
        result = json.loads((folder / "results.json").read_text())
        self.assertEqual(
            result["plan"],
            hashlib.sha256((folder / "PLAN.md").read_bytes()).hexdigest(),
        )
        self.assertEqual(demo.render(), (folder / "demo.html").read_text())
