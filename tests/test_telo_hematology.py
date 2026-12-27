"""No source records needed. Check geometry, masks and controls on synthetic data."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose

from biotwinbench.simulators import telomere_hematology as model
from studies.telomere.hematology import audit, bridge, demo, link, pairing, sources


class BloodPanels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(477)
        self.data = []
        for n in (115, 75):
            s = self.rng.integers(0, 2, n)
            t = self.rng.uniform(0, 90, n)
            t[:9] = np.arange(9) / 9
            h = self.rng.normal(size=(n, 1))
            v = 10 + h - 0.032 * t[:, None] + self.rng.normal(size=(n, 6))
            self.data.append((np.column_stack((t, v)), s))
        self.x, self.y = [link.design(v, 4) for v in self.data]

    def test_age_intervals(self):
        ages = np.array([0, 0.5, 1, 12, 18, 19, 92])
        x = model.clock(ages, np.zeros(len(ages)))
        assert_allclose(x[:, 2:].sum(1), ages)
        assert_allclose(x[4:, 3], 17)
        assert_allclose(x[-1, 2:], [1, 17, 74])

    def test_likelihood_normalization(self):
        train = sources.panel(self.data[0], 3)
        y, s = self.data[1]
        p = model.age_posterior(train, y[:, 1:4], s)
        assert_allclose(p.sum(1), 1)
        self.assertTrue(np.all(p >= 0))

    def test_crps(self):
        ages = np.array([88, 1, 35, 2, 2, 16])
        p = self.rng.dirichlet(np.ones(6), size=11)
        a = self.rng.uniform(0, 95, len(p))
        diff = np.abs(ages[:, None] - ages)
        expected = [
            q @ np.abs(y - ages) - 0.5 * q @ diff @ q for q, y in zip(p, a, strict=True)
        ]
        assert_allclose(model.distribution_loss(ages, p, a)["crps"], expected)
        with self.assertRaises(ValueError):
            model.distribution_loss(ages, p * 0.6, a)

    def test_moments_solve(self):
        train, test = self.data
        m = model.stats(train)
        weights = model.readout(m, "ols")
        z, s = train
        y, t = test
        coef = np.linalg.lstsq(
            np.column_stack((np.ones(len(z)), s, z[:, 1:])), z[:, 0], rcond=None
        )[0]
        predicted = np.column_stack((np.ones(len(y)), t, y[:, 1:])) @ coef
        assert_allclose(predicted, m.predict(weights, y[:, 1:], t))
        assert_allclose(
            model.stats(test).errors(weights), np.mean((predicted - y[:, 0]) ** 2)
        )

    def test_no_empty_stratum(self):
        with self.assertRaises(ValueError):
            model.stats((self.data[0][0], np.zeros(len(self.x))))

    def test_repeated_rows(self):
        z, s = self.data[0]
        i = self.rng.integers(0, len(z), len(z))
        assert_allclose(
            model.stats((z[i], s[i])).cov,
            model.stats((z, s), np.bincount(i, minlength=len(z))).cov,
        )

    def test_masks(self):
        p = pairing.rules(self.x.T @ self.x, 0.05)
        for target in range(4):
            for dropped in range(5):
                if dropped == target:
                    continue
                a = p[:, target, dropped]
                self.assertEqual(a[target + 5], 1)
                if dropped != 4:
                    self.assertEqual(a[dropped + 5], 0)

    def test_ols_equivalence(self):
        p = pairing.rules(self.x.T @ self.x, 0)
        for j in range(4):
            for k in range(5):
                if j == k:
                    continue
                cols = [i for i in range(9) if i not in (j + 5, k + 5)]
                b = np.linalg.lstsq(self.x[:, cols], self.x[:, 5 + j], rcond=None)[0]
                assert_allclose(-p[cols, j, k], b, atol=1e-8)

    def test_focal_masks(self):
        a = pairing.aggregate(np.arange(20).reshape(4, 5))
        self.assertEqual(len(a), 10)
        assert_allclose(a["MNBG"], [1, 5, 13, 17])

    def test_split_is_disjoint(self):
        c, t = bridge.split(self.y, 149)
        self.assertEqual(len(c), 24)
        self.assertEqual(len(np.unique(np.vstack((c, t)), axis=0)), len(self.y))

    def test_row_rebuild(self):
        x = self.x
        c, t = bridge.split(self.y, 149)
        scores = bridge.fit(x.T @ x, c.T @ c, t.T @ t)
        z = audit.complete(self.data[1])
        ids = np.random.default_rng(149).permutation(len(self.y))
        groups = [tuple(d[i] for d in z) for i in (ids[:24], ids[24:])]
        check = audit.independent(audit.complete(self.data[0]), *groups)
        self.assertEqual(set(check), set(scores))
        for key, v in check.items():
            assert_allclose(scores[key], v.mean(), atol=1e-9)

    def test_alignment_preserves_masks(self):
        a, b = self.x.T @ self.x, self.y.T @ self.y
        p = model.align_panel(a, b, pairing.rules(a, 0.05))
        for j in range(4):
            for i in range(4):
                if i != j:
                    assert_allclose(p[j + 5, j, i], 1)
                    assert_allclose(p[i + 5, j, i], 0)
        with self.assertRaises(ValueError):
            model.align_panel(a, b * 0, p)
        with self.assertRaises(ValueError):
            model.align_panel(a, b, p, "unknown")

    def test_alignment_no_shift(self):
        m = self.x.T @ self.x
        c = pairing.rules(m, 0.05)
        assert_allclose(model.align_panel(m, m, c), c, atol=1e-8)

    def test_column_order(self):
        z, s = self.data[0]
        z[:, 1] = np.nan
        self.assertEqual(len(link.design((z, s), 4)), len(z))
        self.assertEqual(len(sources.panel((z, s))[0]), 0)
        z[4, 2] = np.nan
        self.assertEqual(len(link.design((z, s), 4)), len(z) - 1)

    def test_integrity(self):
        with TemporaryDirectory() as folder:
            for file, func in [
                ("aub.xls", sources.load),
                ("colonies.tsv", sources.colonies),
            ]:
                (Path(folder) / file).write_bytes(b"invalid")
                with self.assertRaises(ValueError):
                    func(Path(folder), True)

    def test_archives(self):
        for name in ("stages", "link", "calibration", "pairing", "bridge", "results"):
            plan = "PLAN" if name == "results" else name.upper()
            data = json.loads((demo.HERE / (name + ".json")).read_text())
            self.assertEqual(
                data["plan"],
                hashlib.sha256((demo.HERE / (plan + ".md")).read_bytes()).hexdigest(),
            )
        self.assertEqual(demo.render(), (demo.HERE / "demo.html").read_text())
