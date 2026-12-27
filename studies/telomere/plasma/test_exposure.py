"""Synthetic regression and participant-alignment checks, no workbook needed."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import exposure as ex
else:
    import exposure as ex


def _fixtures():
    rng = np.random.default_rng(127)

    def make(n):
        return np.column_stack(
            (
                rng.integers(18, 61, n),
                rng.integers(2, size=n),
                rng.uniform(1, 12, (n, 3)),
            )
        )

    return make(100), {k: make(n) for k, n in ex.ARMS.items()}


class TestExposure(unittest.TestCase):
    def test_visits_and_overlap(self):
        source, arms = _fixtures()
        source[:, 3] = np.nan
        arms["High Dose"][:, 2] = np.nan
        arms["Placebo"][:, 4] = np.nan
        train, tests = ex._pairs(source, arms)
        self.assertEqual([len(x) for x in tests.values()], [29, 13, 18])
        np.testing.assert_array_equal(train[:, -1], source[:, 4])
        np.testing.assert_array_equal(
            tests["standard"][:16, -1], arms["Revaccination"][:, 3]
        )
        np.testing.assert_array_equal(
            tests["standard"][16:, -1], arms["Single Dose"][:, 4]
        )
        np.testing.assert_array_equal(tests["high"][:, 0], arms["High Dose"][:, 3])
        np.testing.assert_array_equal(tests["placebo"][:5, -1], arms["Placebo"][:, 3])
        _, draws = ex._draw(np.random.default_rng(5), source, arms)
        np.testing.assert_array_equal(
            draws["standard"][16:, 0], draws["placebo"][5:, -1]
        )
        arms["High Dose"][:, 4] = np.nan
        with self.assertRaises(ValueError):
            ex._pairs(source, arms)

    def test_training_only_and_refit(self):
        source, arms = _fixtures()
        train, tests = ex._pairs(source, arms)
        x = tests["standard"][:, :3]
        pred = ex._forecast(train, x)
        np.testing.assert_allclose(ex._forecast(train, x[:1]), pred[:1])
        np.testing.assert_allclose(pred[:, 0], x[:, 0])
        np.testing.assert_allclose(
            pred[:, 1], x[:, 0] + np.mean(train[:, 3] - train[:, 0])
        )
        for j, cols in ((2, 1), (3, 3), (4, 5)):
            # Independent augmented least-squares fit with a free intercept.
            v = np.vstack((train[:, :3], x))
            z = v - v[: len(train)].mean(axis=0)
            v = np.column_stack((z, z[:, :1] * z[:, 1:]))[:, :cols]
            fit = v[: len(train)]
            v = (v - fit.mean(axis=0)) / fit.std(axis=0)
            a = np.column_stack((np.ones(len(v)), v))
            aug = np.vstack((a[: len(train)], np.sqrt(5) * np.eye(cols + 1)[1:]))
            w = np.linalg.lstsq(aug, np.r_[train[:, 3], np.zeros(cols)], rcond=None)[0]
            np.testing.assert_allclose(pred[:, j], a[len(train) :] @ w)
        fresh, _ = ex._draw(np.random.default_rng(8), source, arms)
        self.assertFalse(np.allclose(ex._forecast(fresh, x)[:, 4], pred[:, 4]))

    def test_scoring_and_shift(self):
        source, arms = _fixtures()
        train, tests = ex._pairs(source, arms)
        result = ex._metrics(train, tests)
        tests["standard"][:, 3] += 5
        shifted = ex._metrics(train, tests)
        for k in ("centered_gain_pct", "centered_rmse_kb"):
            np.testing.assert_allclose(result["standard"][k], shifted["standard"][k])
        diff = shifted["standard"]["bias_kb"] - result["standard"]["bias_kb"]
        np.testing.assert_allclose(diff, -5)
        for k, v in result["specificity"].items():
            self.assertAlmostEqual(
                v, result["standard"][k][-1] - result["placebo"][k][-1]
            )

    def test_reject_changed_source(self):
        with TemporaryDirectory() as d:
            (Path(d) / "mmc2.xlsx").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Source changed"):
                ex.run(Path(d))

    def test_plan(self):
        plan = (
            Path(__file__)
            .with_name("EXPOSURE.md")
            .read_bytes()
            .split(b"\n## Results")[0]
        )
        self.assertEqual(sha256(plan).hexdigest(), ex.PLAN_SHA256)
