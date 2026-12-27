"""Regression checks of the assay-transfer research preview. No raw sources required."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if any(find_spec(x) is None for x in ("numpy", "scipy", "openpyxl")):
    raise unittest.SkipTest("Optional held-panel dependencies are unavailable")

import numpy as np
from scipy.special import expit

from biotwinbench.simulators import telomere_heldpanel as engine
from studies.telomere.heldpanel import (
    challenge,
    replay,
    reverse,
    sources,
    stress,
    transfer,
    view,
)
from studies.telomere.heldpanel import evaluate as ev


class PanelChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.x = rng.normal(size=(36, 2))
        self.y = np.tile([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 6)
        self.groups = np.repeat(np.arange(6), 6)

    def test_ridge_first_order_condition(self):
        for degree in [1, 2]:
            m = engine.fit(self.x, self.y, degree, penalty=0.3)
            z = engine.design(self.x, m.center, m.scale, m.degree)
            grad = z.T @ (m.predict(self.x) - self.y) + np.r_[0, m.coef[1:] * 0.3]
            np.testing.assert_allclose(grad, 0, atol=1e-6)

    def test_no_leakage(self):
        anchor = self.groups == 0
        other = self.y.copy()
        other[anchor] = 1 - other[anchor]
        p, c = engine.predict(self.x, self.y, self.groups, True)
        q, d = engine.predict(self.x, other, self.groups, True)
        self.assertEqual(c["0"], d["0"])
        for k in p:
            np.testing.assert_array_equal(p[k][anchor], q[k][anchor])

    def test_singular_predictors(self):
        x = np.ones_like(self.x)
        np.testing.assert_allclose(engine.fit(x, self.y, 2).predict(x), self.y.mean())
        for y in [np.full_like(self.y, np.inf), self.y * 0, self.y + 0.1]:
            with self.assertRaises(ValueError):
                engine.fit(x, y)

    def test_paired_and_ties(self):
        p = np.array([0.9, 0.5, 0.5, 0.1])
        y = np.array([1, 1, 0, 0])
        self.assertEqual(ev.auc(p, y), 0.875)
        r = reverse.performance(y, p, np.array([0, 1, 1, 0]))
        self.assertEqual(r["within"], 0.75)
        self.assertAlmostEqual(r["ap"], (1 + 2 / 3) / 2)
        self.assertIsNone(ev.auc(p, np.zeros(4)))

    def test_shuffle_respects_outer_split(self):
        match = self.groups * 2 + (self.x[:, 0] > 0)
        with patch.object(ev, "outside", return_value=self.y.copy()) as f:
            ev.specificity(
                self.x, self.y, self.groups, "content", 0.1, 127, 3, match=match
            )
        for call in f.call_args_list:
            np.testing.assert_array_equal(call.args[2], self.groups)
            np.testing.assert_array_equal(call.args[0][:, 0], self.x[:, 0])

    def test_midrank_transfer(self):
        x = np.array([[100, 1], [99, 1], [100, 0.0]])
        np.testing.assert_allclose(
            transfer.transform(x, True), [[2 / 3, 1], [1 / 6, 1], [2 / 3, 0]]
        )
        p = transfer.transfer(self.x, self.y, x, True)
        x[:, 0] = x[:, 0] ** 2
        np.testing.assert_allclose(
            p["both"], transfer.transfer(self.x, self.y, x, True)["both"]
        )

    def test_source_subject_weighting(self):
        ids = np.array([0, 1, 1, 2, 1, 0, 3])
        np.testing.assert_array_equal(transfer.first(ids), [0, 1, 3, 6])

    def test_exact_conditional_test(self):
        stats = stress.exact(
            np.array([0, 1, 1, 2]), np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
        )
        self.assertEqual((stats["draws"], stats["tail"], stats["wins"]), (4, 0.25, 2))

    def test_transferred_model(self):
        x, y = transfer.liposarcoma()
        coefs = view.read("reverse")["forward"]["parameters"]
        t = transfer.transform(x, True)
        for name, cols in engine.SUBSETS.items():
            b = coefs[name]
            p = expit(b[0] + t[:, cols] @ b[1:])
            self.assertAlmostEqual(
                view.read("transfer")["direct"]["models"][name]["brier"],
                np.mean((p - y) ** 2),
            )
        self.assertEqual(int(y.sum()), 11)

    def test_matrix(self):
        dots, counts = view.matrix()
        self.assertEqual(dots.count("add cross"), 8)
        self.assertEqual(dots.count("err same"), 4)
        self.assertEqual(dots.count("same"), 55)
        self.assertEqual(
            counts, [["151 / 165", "159 / 165", "+8"], ["51 / 55", "51 / 55", "+0"]]
        )

    def test_cached_archive(self):
        replay.verify()
        self.assertTrue(view.read("results")["passed"])
        self.assertFalse(view.read("transfer")["direct"]["passed"])
        self.assertFalse(view.read("transfer")["rna"]["passed"])
        self.assertFalse(view.read("reverse")["passed"])
        self.assertEqual(view.read("stress")["omission"]["wins"], 66)
        with self.assertRaises(ValueError):
            replay.compare({"test": float("nan")}, {"test": float("nan")})
        with self.assertRaises(ValueError):
            replay.compare([1, 2], [1, 2, 3])

    def test_reject_bad_sources(self):
        with self.assertRaises(ValueError):
            sources.check_cache(ev.HERE)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "t2.xlsx").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                sources.load(path)
            (path / "t2.xlsx").unlink()
            (path / "t2.xlsx").symlink_to(path / "no")
            with self.assertRaises(ValueError):
                sources.load(path)


class Commitment(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.inputs = root / "inputs.csv"
        self.labels = root / "labels.csv"
        x, y = transfer.liposarcoma()
        h = view.read("limits")["dd"]
        self.body = "case,type,order,activity\n" + "".join(
            f"{i},{t},{i},{int(x[i, 1])}\n" for i, t in enumerate(h)
        )
        self.inputs.write_text(self.body)
        self.commit = challenge.forecast(self.inputs)[0]
        self.labels.write_text(
            "case,circle\n"
            + "".join(f"{i},{int(y[i])}\n" for i in reversed(range(len(y))))
        )

    def test_against_frozen_tumor_predictions(self):
        report = challenge.score(self.inputs, self.commit, self.labels, 100)
        self.assertFalse(report["passes"])
        for k, v in report["models"].items():
            self.assertAlmostEqual(
                v["brier"], view.read("transfer")["direct"]["models"][k]["brier"]
            )
            self.assertEqual(v["pairs"], 55)
        self.assertEqual(report["comparisons"]["content"]["within_delta"], 0)

    def test_changed_data_fails_before_labels(self):
        self.inputs.write_text(self.body.replace("0,1,0,0", "0,1,2,0"))
        self.labels.unlink()
        with self.assertRaisesRegex(ValueError, "changed"):
            challenge.score(self.inputs, self.commit, self.labels)

    def test_refuses_extra_columns_or_cases(self):
        self.inputs.write_text(self.body.replace("activity", "activity,circle"))
        with self.assertRaises(ValueError):
            challenge.forecast(self.inputs)
        self.inputs.write_text(self.body)
        with self.labels.open("a") as f:
            f.write("100,0\n")
        with self.assertRaisesRegex(ValueError, "roster"):
            challenge.score(self.inputs, self.commit, self.labels)

    def test_duplicate_labels(self):
        with self.labels.open("a") as f:
            f.write("0,0\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            challenge.score(self.inputs, self.commit, self.labels)
