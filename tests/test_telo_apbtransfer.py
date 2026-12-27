"""No public data or cache required for the microscopy transfer checks."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if any(find_spec(x) is None for x in ("numpy", "scipy", "openpyxl")):
    raise unittest.SkipTest("Optional microscopy dependencies are unavailable")

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from studies.telomere.apbtransfer import evaluate as ev
from studies.telomere.apbtransfer import replay, sources


class MicroscopyTransfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(224)
        self.x = rng.integers(0, 6, (31, 2))
        self.y = (self.x.sum(axis=1) > 5).astype(float)
        self.incoming = rng.integers(-2, 4, (15, 2))
        self.target = np.array([0, 1, 1] * 5, dtype=float)

    def test_midranks(self):
        values = np.array([[2, 0], [1, 0], [2, 0], [3, 0]])
        np.testing.assert_allclose(
            ev.ranks(values), [[0.5, 0.5], [0.125, 0.5], [0.5, 0.5], [0.875, 0.5]]
        )
        with self.assertRaises(ValueError):
            ev.ranks([[0, np.nan]])

    def test_ambiguous_calls(self):
        calls = np.array(["Negative", "Dim", "Positive", "Infrequent"])
        x = self.x[:4]
        a, b = ev.training(x, calls)
        np.testing.assert_array_equal(a, x[[0, 2]])
        np.testing.assert_array_equal(b, [0, 1])
        np.testing.assert_array_equal(ev.training(x, calls, False)[1], [0, 0, 1, 0])
        np.testing.assert_array_equal(ev.training(x, calls, True)[1], [0, 1, 1, 1])

    def test_study_scales_are_separate(self):
        p = ev.predict(self.x, self.y, self.incoming)
        q = ev.predict(self.x * 2 + 8, self.y, np.exp(self.incoming))
        np.testing.assert_allclose(p, q)
        rev = ev.predict(self.x, self.y, self.incoming[::-1])
        np.testing.assert_allclose(p, rev[::-1])
        other = ev.predict(self.x, self.y, np.vstack((self.incoming, [20, 15])))
        self.assertFalse(np.allclose(p, other[:-1]))

    def test_independent_fit(self):
        def fractions(x):
            diff = x[:, None] - x[None, :]
            return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=1)

        x, incoming = fractions(self.x), fractions(self.incoming)
        mean, sd = x.mean(axis=0), x.std(axis=0)
        z = (x - mean) / sd

        def loss(beta):
            h = z @ beta[1:] + beta[0]
            return (np.logaddexp(0, h) - self.y * h).sum() + 0.5 * (beta[1:] ** 2).sum()

        beta = minimize(loss, np.zeros(3), method="BFGS", tol=1e-8).x
        expected = expit((incoming - mean) / sd @ beta[1:] + beta[0])
        calculated = ev.predict(self.x, self.y, self.incoming)
        np.testing.assert_allclose(calculated[:, 2], expected, atol=1e-6)

    def test_metrics_and_ties(self):
        p = np.array([[0.5], [0.5], [1.0], [0.0]])
        y = np.array([1.0, 0.0, 1.0, 0.0])
        np.testing.assert_allclose(ev.metrics(y, p), [[0.125, 0.875]])
        self.assertTrue(np.isnan(ev.metrics(y * 0, p)[0, 1]))
        scores = np.array([[0.2, 0.8], [0.25, 0.5], [0.15, 0.9]])
        np.testing.assert_allclose(
            ev.differences(scores), [[0.05, 25, 0.1], [0.10, 40, 0.4]]
        )

    def test_joint_resampling_and_single_class_omissions(self):
        x = np.array([[0, 0], [1, 1], [3, 3], [4, 4]])
        y = np.array([0, 0, 1, 1], dtype=float)
        report = ev.bootstrap(x, y, x, y, draws=80, seed=73)
        self.assertGreater(report["skipped_training"], 0)
        self.assertGreater(report["skipped_auc_only"], 0)
        self.assertEqual(report["gains"]["circle"], report["gains"]["content"])
        self.assertEqual(report, ev.bootstrap(x, y, x, y, draws=80, seed=73))

    def test_private_cache_and_checksum(self):
        with self.assertRaisesRegex(ValueError, "outside the checkout"):
            sources.perot(replay.HERE)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "perot1.xlsx"
            path.write_bytes(b"wrong workbook")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                sources.perot(d)
            path.unlink()
            path.symlink_to("other.xlsx")
            with self.assertRaisesRegex(ValueError, "symlink"):
                sources.perot(d)

    def test_aggregate_record(self):
        result = json.loads((replay.HERE / "results.json").read_text())
        self.assertEqual(result["plan_sha256"], replay.PLAN)
        self.assertEqual(result["primary"]["training_lines"], 36)
        self.assertEqual(result["primary"]["observed_tumors"], 62)
        self.assertEqual(result["paired_95"]["draws"], 4000)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
