"""Grouped refits, partial identification, and external controls for TeloBench."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_paternal as model
from studies.telomere.paternal import audit, external, pairing, replay, sources


class TestParentalContrast(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(28)
        self.rows = self.rng.normal(size=(24, 6)) * [700, 4, 900, 700, 5, 6] + [
            6500,
            10,
            6000,
            5900,
            30,
            32,
        ]
        self.w = self.rng.multinomial(24, np.ones(24) / 24, size=4)

    def test_target_blind(self):
        r = self.rows.copy()
        r[2, 0] += 1000
        w = np.vstack([np.ones(24), self.w])
        a, _ = model.predict_errors(self.rows, w)
        b, _ = model.predict_errors(r, w)
        for k in a:
            np.testing.assert_allclose(b[k][:, 2] - a[k][:, 2], 1000)

    def test_multiplicity(self):
        errors, _ = model.predict_errors(self.rows, self.w)
        for j, counts in enumerate(self.w):
            data = np.repeat(self.rows, counts, axis=0)
            y, x, u = model.design(data)
            _, xx, uu = model.design(self.rows)
            for i in np.where(counts)[0]:
                take = np.repeat(np.arange(24), counts) != i
                b = np.linalg.lstsq(x[take], (y - 28.5 * u)[take], rcond=None)[0]
                self.assertAlmostEqual(
                    self.rows[i, 0] - xx[i] @ b - 28.5 * uu[i], errors["sperm"][j, i]
                )

    def test_switch(self):
        w = np.ones((1, len(self.rows)))
        a, u = model.predict_errors(self.rows, w)
        b, v = model.predict_errors(self.rows[:, [0, 1, 3, 2, 5, 4]], w)
        np.testing.assert_allclose(u, -v)
        for k in ("free", "ages", "midpoint", "history"):
            np.testing.assert_allclose(a[k], b[k])
        np.testing.assert_allclose(a["sperm"], b["swap"])

    def test_full_curve(self):
        a, u = model.predict_errors(self.rows, np.ones((1, len(self.rows))))
        q = model.curve(a["midpoint"], u)
        for k in [-83, 0, 16, 28.5, 72]:
            estimate = q["a"] - 2 * q["b"] * k + q["c"] * k * k
            self.assertAlmostEqual(np.sqrt(estimate), audit.fit(self.rows, k))

    def test_bad(self):
        with self.assertRaises(ValueError):
            model.predict_errors(self.rows, -self.w)
        with self.assertRaises(ValueError):
            model.design(self.rows[:, :4])
        with self.assertRaises(ValueError):
            model.errors(np.eye(6), np.ones((6, 1)), np.ones((1, 6)))

    def test_every_matching(self):
        # 3 and 4 entries on 5 potential people.
        terms = [np.array([1.0, 8.0, 10.0]), np.array([-3.0, -4.0, -1.0, -9.0])]
        d = pairing.interval(terms, 2)
        choices = []
        for assigned in itertools.permutations(range(5), 4):
            choices.append(
                np.mean(
                    [terms[0][i] + terms[1][j] for j, i in enumerate(assigned) if i < 3]
                )
            )
        np.testing.assert_allclose(
            [min(choices), max(choices)], [d["lower"], d["upper"]]
        )
        np.testing.assert_allclose(audit.subset(terms, 2), [min(choices), max(choices)])

    def test_four_way(self):
        terms = [self.rng.normal(size=n) for n in (7, 8, 8, 9)]
        d = pairing.interval(terms, 5)
        np.testing.assert_allclose(audit.subset(terms, 5), [d["lower"], d["upper"]])
        with self.assertRaises(ValueError):
            pairing.interval(terms, 0)

    def test_external(self):
        y = self.rng.normal(size=(24, 9))
        y[::2, 2] = np.nan
        profile = np.arange(9.0)
        old, q, z = external.predictions(y, profile, self.w)
        y[3, :] += 500
        new, _, _ = external.predictions(y, profile, self.w)
        for k in ("calibrated", "mean", "ends"):
            np.testing.assert_allclose(new[k][:, 3], old[k][:, 3])
        np.testing.assert_allclose(q.sum(1), 1)
        self.assertTrue(np.isfinite(z).all())

    def test_constant(self):
        y = self.rng.normal(size=(24, 12))
        y[1, :6] = np.nan
        stats = external.stats(y, np.arange(12.0), self.w)
        for k in ("mean", "fixed"):
            np.testing.assert_allclose(
                stats["centered_rmse_" + k], stats["centered_rmse_zero"]
            )
        np.testing.assert_allclose(
            stats["rmse_fixed"] ** 2,
            stats["rmse_zero"] ** 2 - 896 * stats["gap"] + 448**2,
        )

    def test_bad_source(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "trio-source.zip").write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                sources.source(root, True)

    def test_replay(self):
        a, b, c, d = replay.verify()
        self.assertFalse(a["passed"])
        self.assertEqual(c["unique"]["passed"], [])
        self.assertGreater(b["arms"]["all"]["lower"], 0)
        self.assertLess(b["older_minus_younger"]["complete"]["lower"], 0)
        self.assertLess(d["unique"]["oracle_pct"], 0.07)
