"""Synthetic holdout, transfer and hindsight checks for telomere_flight."""

import unittest

import numpy as np

from biotwinbench.simulators import telomere_flight as m
from studies.telomere.flight import direct, offset, replay, view


class TestFlight(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(620)
        self.raw = np.exp(self.rng.normal(0.0, 0.35, size=(12, 4)))
        self.x = m.design(self.raw)
        self.y = 0.8 * self.x[:, 0] + 0.25 * self.x[:, 2] + self.rng.normal(0, 0.1, 12)

    def test_design_transforms_and_rejects_nonpositive(self):
        row = np.array([[4.0, 9.0, 16.0, 4.0]])
        d = m.design(row)
        np.testing.assert_allclose(
            d,
            [[0.5 * np.log(36.0), np.log(2.25), 0.5 * np.log(64.0), np.log(0.25)]],
        )
        for bad in [
            np.zeros((2, 4)),
            np.array([[1.0, -2.0, 3.0, 4.0]]),
            np.ones((3, 3)),
            np.array([[1.0, np.nan, 2.0, 3.0]]),
        ]:
            with self.assertRaises(ValueError):
                m.design(bad)

    def test_predict_withholds_entire_bootstrap_weight(self):
        weights = np.array(
            [[2.0, 3.0, 1.0, 0.0, 1.0, 2.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]]
        )
        p1 = m.predict(self.x[:, :3], self.y, weights=weights, penalty=0.25)
        y_perturbed = self.y.copy()
        y_perturbed[1] += 500.0
        p2 = m.predict(self.x[:, :3], y_perturbed, weights=weights, penalty=0.25)
        self.assertAlmostEqual(float(p1[0, 1]), float(p2[0, 1]), places=11)

    def test_predict_matches_independent_augmented_lstsq(self):
        for penalty in (0.0, 0.25, 1.5):
            for cols in (0, 1, 2, 3, 4):
                got = m.predict(self.x[:, :cols], self.y, penalty=penalty)[0]
                want = direct.augmented_loo(self.x[:, :cols], self.y, penalty)
                np.testing.assert_allclose(got, want, atol=1e-10)

    def test_invalid_panels_rejected(self):
        with self.assertRaises(ValueError):
            m.predict(self.x, self.y, weights=np.array([[5, 4, 3] + [0] * 9]))
        with self.assertRaises(ValueError):
            m.predict(self.x, self.y, penalty=-0.1)
        with self.assertRaises(ValueError):
            m.compare(self.x, np.ones(len(self.x)))

    def test_transfer_uses_no_destination_outcomes_and_matches_direct(self):
        src = np.column_stack([self.raw[:, 0], self.raw[:, 2], np.exp(self.y)])
        dst = np.column_stack(
            [self.raw[:7, 1] * 3.0, self.raw[:7, 3] * 0.4, np.ones(7)]
        )
        got = m.transfer(src, dst[:, :2])
        want = direct.direct_transfer(src, dst)
        np.testing.assert_allclose(got, want, atol=1e-10)
        with self.assertRaises(ValueError):
            m.transfer(src, np.ones((6, 2)))

    def test_hindsight_quadratic_roots(self):
        target = np.exp(self.y)
        b = offset.hindsight_bound(self.raw[:, :2], self.raw[:, 2:], target)
        for root in b["unshifted_roots"]:
            self.assertAlmostEqual(offset.unshifted_ratio(b, root), 1.0, places=11)
        self.assertLessEqual(offset.unshifted_ratio(b, b["optimal_beta"]), 1.0)

    def test_view_range_guard_and_archive_replay(self):
        with self.assertRaises(ValueError):
            view.coords([10.0, 20.0, 30.0])
        archives = replay.check()
        self.assertFalse(archives["results"]["passes"])
        self.assertFalse(archives["results"]["transfer"]["passes"])


if __name__ == "__main__":
    unittest.main()
