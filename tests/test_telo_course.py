"""Reproduce the score contrasts and check exclusion, censoring and risk sets."""

import json
import unittest
from itertools import product

import numpy as np

from biotwinbench.simulators.telomere_course import cox_scores, log_rates, project
from studies.telomere.course import evaluate, risk, transfer


class CourseTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(973)
        self.x = rng.normal(size=(20, 4))
        self.x[2, 1] = np.nan
        self.x[:, 3] = 2.0
        self.a = rng.uniform(0.7, 1.3, size=20)
        self.y = np.tile([1.0, 0.0], 10)
        self.r = np.column_stack((np.repeat(np.arange(1, 11), 2), self.y))

    def test_boundary(self):
        r = np.array([[120, 0], [120, 1], [119, 0], [121, 1], [119, 1]])
        keep, y = evaluate.outcome(r, 120)
        np.testing.assert_array_equal(keep, [True, True, False, True, True])
        np.testing.assert_array_equal(y, [0, 1, 0, 0, 1])

    def test_completions(self):
        p = np.array([0.2, 0.6, 0.4, 0.6, 0.2])
        q = np.array([0.3, 0.5, 0.7, 0.2, 0.1])
        y = np.array([0, 1])
        scores = []
        for ext in product([0, 1], repeat=3):
            z = np.r_[y, list(ext)]
            scores.append(np.mean((p - z) ** 2 - (q - z) ** 2))
        np.testing.assert_allclose(evaluate.bounds(y, p, q), [min(scores), max(scores)])

    def test_constant(self):
        z = np.ones_like(self.x)
        pred = project(z, self.y, self.a, mode="clinical")[0]
        np.testing.assert_allclose(pred, (self.y.sum() - self.y) / 19)
        np.testing.assert_allclose(project(z, self.y, self.a, coefficient=0)[0], pred)

    def test_shift_invariance(self):
        a = project(self.x, self.y, self.a)
        np.testing.assert_allclose(a, project(self.x, self.y, self.a + 0.1), atol=1e-9)

    def test_holdout(self):
        wt = np.ones((1, 20))
        wt[0, 1] = 5
        for m in evaluate.MODES:
            p = project(self.x, self.y, self.a, mode=m, counts=wt)
            y = self.y.copy()
            y[1] = 1
            q = project(self.x, y, self.a, mode=m, counts=wt)
            self.assertAlmostEqual(p[0, 1], q[0, 1])
            keep = np.arange(20) != 1
            pred = project(
                self.x[keep],
                self.y[keep],
                self.a[keep],
                mode=m,
                external=(self.x[~keep], self.a[~keep]),
            )
            self.assertAlmostEqual(p[0, 1], pred[0, -1])

    def test_continuous(self):
        y = np.nan_to_num(self.x[:, 0] * 1.7)
        p = project(self.x, y, self.a, mode="clinical", binary=False, penalty=1e-7)
        np.testing.assert_allclose(p[0], y, atol=1e-5)

    def test_no_assay(self):
        a = project(self.x, self.y, self.a, mode="clinical")
        b = project(self.x, self.y, self.a[::-1], mode="clinical")
        np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            project(self.x, self.y, -self.a)
        with self.assertRaises(ValueError):
            project(self.x, self.y, self.a, mode="unknown")
        with self.assertRaises(ValueError):
            project(self.x, self.y * 0, self.a)

    def test_comparable(self):
        i, j = risk.comparable(np.array([[5, 1], [5, 0], [3, 0], [6, 1], [7, 0]]))
        self.assertEqual(list(zip(i, j)), [(0, 3), (0, 4), (3, 4)])

    def test_constant_rate(self):
        h = np.array([[1, 2]])
        s = log_rates(np.ones_like(self.x), self.a, self.r, h, "clinical")
        t, y = np.delete(self.r, h[0], axis=0).T
        np.testing.assert_allclose(s, np.log(y.sum() / t.sum()))

    def test_survival_exclusion(self):
        h = np.array([[2, 7]])
        w = np.ones((1, 20))
        w[0, h[0]] = 0
        r = self.r.copy()
        r[h[0]] = np.array([[70, 0], [44, 1]])
        for m in evaluate.MODES:
            np.testing.assert_allclose(
                log_rates(self.x, self.a, r, h, m),
                log_rates(self.x, self.a, self.r, h, m),
            )
            np.testing.assert_allclose(
                cox_scores(self.x, self.a, r, w, m),
                cox_scores(self.x, self.a, self.r, w, m),
                atol=1e-10,
            )

    def test_cox_no_information(self):
        w = np.ones((1, 20))
        r = self.r.copy()
        r[:, 0] = 8
        r[:, 1] = 1
        np.testing.assert_allclose(
            cox_scores(self.x, self.a, r, w, "clinical"), 0, atol=1e-11
        )

    def test_order_preserved(self):
        w = np.ones((1, 20))
        np.testing.assert_allclose(
            cox_scores(self.x, self.a, self.r, w, "fixed"),
            cox_scores(self.x, self.a, self.r**2, w, "fixed"),
        )

    def test_archive(self):
        d = json.loads((evaluate.HERE / "results.json").read_text())
        self.assertFalse(d["conversion_gate"])
        r = json.loads((evaluate.HERE / "course.json").read_text())
        for k in ["progression", "relapse"]:
            horizon = r["yearly"][k]["rows"]["10"]
            self.assertAlmostEqual(horizon["gain"], d[k]["against"]["clinical"]["gain"])
            self.assertEqual(horizon["n"], d[k]["n"])
        self.assertGreater(r["paired"]["120"]["refit"][0], 0)
        self.assertLess(r["paired"]["60"]["refit"][0], 0)

    def test_transfer_blind(self):
        src = np.column_stack((np.nan_to_num(self.x[:, :3]), self.a, self.y))[None]
        test = src[:, ::-1].copy()
        for kind in ("linear", "quadratic", "rank"):
            before = transfer.fits(src, test, kind)
            test[:, :, 4] = 1 - test[:, :, 4]
            after = transfer.fits(src, test, kind)
            for k in before:
                np.testing.assert_array_equal(before[k], after[k])

    def test_transfer_assay_units(self):
        src = np.column_stack((np.nan_to_num(self.x[:, :3]), self.a, self.y))[None]
        test = src[:, ::-1].copy()
        before = transfer.fits(src, test, "linear")
        test[:, :, 3] *= 80
        after = transfer.fits(src, test, "linear")
        for k in before:
            np.testing.assert_allclose(before[k], after[k], atol=1e-10)

    def test_transfer_null(self):
        src = np.column_stack((np.nan_to_num(self.x[:, :3]), self.a, self.y))[None]
        test = src[:, ::-1].copy()
        before = transfer.fits(src, test, "linear")
        test[:, :, 3] = self.a
        after = transfer.fits(src, test, "linear")
        np.testing.assert_array_equal(before["clinical"], after["clinical"])
