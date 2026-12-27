"""Synthetic regression checks for the blood assay sensitivity study."""

import json
import unittest
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_course import (
    cox_scores,
    event_curves,
    followup,
    shortness,
)
from studies.telomere.course import assay, calibration


class AssayTest(unittest.TestCase):
    def setUp(self):
        self.rec = np.array([[1, 0], [2, 1], [2, 1], [3, 0], [4, 1]], float)
        self.w = np.array([[1, 1, 1, 1, 0]], float)
        self.held = np.array([4])
        self.t = np.arange(1, 6)

    def test_tied_hazard(self):
        p = event_curves(self.rec, self.w, np.zeros_like(self.w), self.held, self.t)
        np.testing.assert_allclose(p[0], [0] + [1 - np.exp(-2 / 3)] * 4)
        self.assertTrue(np.all(np.diff(p) >= 0))

    def test_left_limit(self):
        y, k, s = followup(self.rec, self.w, self.held, self.t)
        np.testing.assert_array_equal(y[0], [0, 0, 0, 1, 1])
        self.assertTrue(k.all())
        np.testing.assert_allclose(s[0], [1, 0.75, 0.75, 0, 0])

    def test_censoring_at_event(self):
        self.rec[-1, 0] = 2
        _, _, s = followup(self.rec, self.w, self.held, self.t)
        np.testing.assert_allclose(s[0], [1, 0.75, 0.75, 0.75, 0.75])
        self.rec[-1, 1] = 0
        _, k, _ = followup(self.rec, self.w, self.held, self.t)
        np.testing.assert_array_equal(k[0], [1, 1, 0, 0, 0])

    def test_no_leak(self):
        for f in (followup, event_curves):
            args = [self.rec, self.w + 1]
            if f == event_curves:
                args.append(self.w)
            with self.assertRaises(ValueError):
                f(*args, self.held, self.t)

    def test_excluded_label(self):
        x = np.arange(10.0).reshape(5, 2)

        def predict():
            eta = cox_scores(x, np.ones(5), self.rec, self.w, "clinical")
            return event_curves(self.rec, self.w, eta, self.held, self.t)

        before = predict()
        self.rec[-1] = [1, 0]
        np.testing.assert_allclose(predict(), before)

    def test_no_support_and_copies(self):
        counts = np.array([[1, 2, 1, 1, 3], [0, 1, 0, 0, 1]])
        group, held, w, _, _, valid, _ = assay.folds(self.rec, counts)
        self.assertFalse(valid[0])
        self.assertTrue(np.all(w[np.arange(len(w)), held] == 0))
        np.testing.assert_array_equal(
            w.sum(1), counts[group].sum(1) - counts[group, held]
        )

    def test_batch(self):
        x = np.arange(10.0).reshape(5, 2)
        w = np.array([[1.0, 0, 2, 2, 3], [0, 1, 1, 3, 0]])
        batch = np.stack([x, x**2])
        pred = cox_scores(batch, np.ones(5), self.rec, w, "clinical")
        for j in range(2):
            single = cox_scores(
                batch[j], np.ones(5), self.rec, w[j : j + 1], "clinical"
            )
            np.testing.assert_allclose(pred[j], single[0], atol=1e-10)

    def test_scale_and_ties(self):
        q = np.array([1.0, 2.0, 3.0, 4.0])
        d = np.zeros((4, 2))
        np.testing.assert_allclose(shortness(q, d, q, d), [0.875, 0.625, 0.375, 0.125])
        d[:, 0] = [23, 45, 39, 41]
        np.testing.assert_allclose(
            shortness(q, d, q, d), shortness(1.1 * q, d, 1.1 * q, d)
        )
        with self.assertRaises(ValueError):
            shortness(q, d, q - 1, d)

    def test_report(self):
        d = json.loads((assay.HERE / "assay.json").read_text())
        self.assertEqual(
            sha256((assay.HERE / "ASSAY.md").read_bytes()).hexdigest(), d["plan"]
        )
        for key in ("progression", "relapse"):
            v = d[key]
            self.assertFalse(v["passed"])
            self.assertEqual(v["refit"]["n"], 2000)
            self.assertEqual(len(v["scale"]), 21)
            for k, m in v["mean_run"].items():
                self.assertAlmostEqual(m["mean"], np.mean(m["weighted"]), places=5)
                if k in ("adjusted", "rank", "clinical", "flex"):
                    self.assertEqual(
                        {r["mean"][k] for r in v["scale"].values()}, {m["mean"]}
                    )
        self.assertEqual(
            calibration.render(), (assay.HERE / "calibration.html").read_text()
        )
