import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_divisions as m
from biotwinbench.simulators.telomere_respiratory import fit
from studies.telomere.divisions import shift, sources


class Divisions(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(511)
        self.groups = [
            m.Cohort(
                {key: gen.normal(size=n) for key in m.CLUSTER},
                gen.uniform(1, 10, n),
                gen.integers(2, size=n),
            )
            for n in [29, 18, 16]
        ]

    def test_ties(self):
        g = m.Cohort({}, np.array([1, 2, 2, 3]), np.array([0, 1, 1, 0]))
        self.assertEqual(
            list(zip(g.i.tolist(), g.j.tolist(), strict=True)), [(1, 3), (2, 3)]
        )
        with self.assertRaises(ValueError):
            g.weights(np.array([1, 0, 0, 2]))

    def test_empty(self):
        for t in (np.array([0.0, 1.0]), np.ones(2), np.array([1.0, np.nan])):
            with self.assertRaises(ValueError):
                m.Cohort({}, t, np.ones(2))

    def test_solver(self):
        g = self.groups[0]
        x = m.design(self.groups, "link")[0]
        w = g.weights(np.arange(len(g.time)) % 4)
        np.testing.assert_allclose(g.fit(x, w), fit(x[g.i] - x[g.j], w, 0.3), atol=1e-9)

    def test_no_held_labels(self):
        xs = m.design(self.groups, "link")
        self.groups[1].status[:] = 0
        self.groups[2].time[:] *= 5
        for a, b in zip(xs, m.design(self.groups, "link"), strict=True):
            np.testing.assert_equal(a, b)

    def test_no_held_scaling(self):
        a = m.design(self.groups, "link")
        self.groups[1].x["shelterin"] += 10
        b = m.design(self.groups, "link")
        for i in [0, 2]:
            np.testing.assert_equal(a[i], b[i])

    def test_identity(self):
        g = self.groups[1]
        x, y = (g.x[k] for k in m.LINK)
        a, b, c = m.split_product(x, y)
        np.testing.assert_allclose(a + b + c, x * y, atol=1e-12)
        np.testing.assert_allclose(m.split_product(x + 80, y - 40)[0], a, atol=1e-12)

    def test_ablation(self):
        a, b = m.ablate(self.groups)
        x = m.design(self.groups, "link")
        np.testing.assert_equal(a[0], x[0])
        np.testing.assert_equal(b[0], x[0])
        for i in (1, 2):
            g = self.groups[i]
            np.testing.assert_equal(x[i][:, :-1], a[i][:, :-1])
            v = (a[i] + b[i] - x[i])[:, -1]
            np.testing.assert_allclose(v[g.i] - v[g.j], 0, atol=1e-12)

    def test_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "participants.txt").write_text("bad")
            with self.assertRaises(ValueError):
                sources.verify(folder)

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            sources.unique([{"id": 1}] * 2, "id")

    def test_assay(self):
        x = [np.arange(7.0)[:, None]] * 2
        y = [np.arange(7.0)] * 2
        w = [np.ones(7)] * 2
        before = m.ridge_assay(x, y, w)
        after = m.ridge_assay(x, [y[0], y[1] + 5], w)
        np.testing.assert_allclose(before[:, 0], after[:, 0])
        self.assertGreater(after[0, 1], before[0, 1])

    def test_resampling(self):
        counts = next(shift.indices(self.groups))
        for c, g in zip(counts, self.groups, strict=True):
            np.testing.assert_allclose(g.weights(c), g.weights())
