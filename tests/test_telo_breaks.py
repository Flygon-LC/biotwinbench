import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_breaks as m
from studies.telomere.breaks import audit, replay, sources


def dummy():
    rng = np.random.default_rng(128)
    return (
        rng.normal(size=(12, 22, 2)),
        rng.uniform(15, 150, (22, 2)),
        rng.poisson(2, (12, 22, 2, 5)),
    )


class ArmTests(unittest.TestCase):
    def test_identity(self):
        replay.check()

    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            (dest / "fig4.csv").write_bytes(b"x")
            with self.assertRaises(ValueError):
                sources.table(dest, "fig4.csv", False)

    def test_filters(self):
        t, s, v = dummy()
        t[0, 0, 1] = np.nan
        v[0, 1, 0] = 0
        self.assertEqual(len(m.prepare(t, s, v)[0]), 12 * 17 - 1)
        self.assertEqual(len(m.prepare(t, s, v, "all")[0]), 12 * 22 - 1)
        self.assertLess(len(m.prepare(t, s, v, "present")[0]), 12 * 17 - 1)

    def test_sign(self):
        t, s, v = dummy()
        np.testing.assert_allclose(
            m.prepare(t, s, v)[2],
            -m.prepare(t[:, :, ::-1], s[:, ::-1], v[:, :, ::-1])[2],
        )

    def test_held_out(self):
        t, s, v = dummy()
        a = m.prepare(t, s, v)
        v[0, 2] += 500
        b = m.prepare(t, s, v)
        for control in [False, True]:
            old = m.fit(a, 0, control)
            new = m.fit(b, 0, control)
            for x, y in zip(old[:2], new[:2], strict=True):
                np.testing.assert_allclose(x[:, 2], y[:, 2], atol=1e-9)
                if not control:
                    np.testing.assert_allclose(x, y)
            np.testing.assert_allclose(old[2], new[2])

    def test_training_features(self):
        t, s, v = dummy()
        train = np.arange(len(t)) > 0
        a = m.prepare(t, s, v)
        t[0] += 20
        b = m.prepare(t, s, v)
        for x, y in zip(
            m.design(a, train, True), m.design(b, train, True), strict=True
        ):
            np.testing.assert_allclose(x[:, a[0] != 0], y[:, a[0] != 0])

    def test_upper_limit(self):
        w = np.full(4, 0.25)
        x = np.array([[1], [-1], [1], [-1]])
        self.assertAlmostEqual(audit.maximum(x, x[:, 0], w), 100)
        self.assertAlmostEqual(audit.maximum(x, np.ones(4), w), 0)

    def test_recovery(self):
        g, _, y, *_ = data = m.prepare(*dummy())
        for k in [0, 1]:
            p, _ = m.run(data, k, 3)
            self.assertEqual(p.shape, (4, 6, len(g)))
            self.assertEqual(y.shape, (6, len(g)))
            np.testing.assert_allclose(audit.literal(data, k), p[1:3, 0], atol=1e-8)
