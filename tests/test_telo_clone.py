import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clone as model
from studies.telomere.clone import audit, joins, replay, sources
from studies.telomere.clone import signature as s


def sample(n=55):
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, 3))
    z = rng.uniform(size=n)
    return {
        "x": x,
        "normal": rng.normal(size=n),
        "y": 3 * z + x[:, 0] + rng.normal(size=n) * 0.2,
        "z": z,
        "g": np.arange(n),
        "status": np.zeros(n),
    }


class TestClone(unittest.TestCase):
    def test_sign(self):
        x = np.arange(1.0, 6.0)
        self.assertEqual(model.slope(x, x, np.ones(5)), 0)
        self.assertEqual(model.slope(x, -2 * x, np.ones(5)), -2)

    def test_unpaired(self):
        x = np.arange(1.0, 6.0)
        a = [("a", x, x + 2, x), ("b", x + 1, x, x)]
        b = [("a", x, x[::-1] + 2, x), a[1]]
        for v, w in zip(
            model.contrasts([(0, a)]), model.contrasts([(0, b)]), strict=True
        ):
            np.testing.assert_allclose(v, w)

    def test_group_weights(self):
        ids = np.array([[7, 1], [7, 1], [7, 2], [2, 0]])
        np.testing.assert_allclose(
            model.weights(ids).mean(0), [0.125, 0.125, 0.25, 0.5]
        )
        np.testing.assert_allclose(s.weight(ids[:, 0]), [1 / 6, 1 / 6, 1 / 6, 0.5])

    def test_exact_bootstrap(self):
        a, p = model.bootstrap(5)
        np.testing.assert_allclose(p @ a, np.full(5, 0.2))
        self.assertAlmostEqual(p.sum(), 1)
        self.assertAlmostEqual(p.max(), 120 / 3125)

    def test_donors(self):
        g = np.repeat(np.arange(10), np.arange(1, 11))
        counts = np.zeros_like(g)
        for held in s.folds(g, 101):
            counts += held
            self.assertFalse(set(g[held]) & set(g[~held]))
        np.testing.assert_array_equal(counts, 1)

    def test_hidden_outcomes(self):
        x, y, z, g, _ = s.design(sample(), "main")
        mask = g % 4 > 0
        for q in [True, False]:
            p, b = s.fit(x, y, z, g, q, mask, 93)
            u, c = s.fit(x, np.where(mask, y, np.nan), z, g, q, mask, 93)
            np.testing.assert_array_equal(u, p)
            self.assertEqual(b, c)

    def test_control_omitted(self):
        d = sample()
        x, y, *_ = s.design(d, "normal")
        np.testing.assert_array_equal(d["x"], x)
        np.testing.assert_array_equal(d["normal"], y)

    def test_field_mismatch(self):
        a = {
            tag + " " + field: 1.0
            for tag in ["Tumor", "Normal"]
            for field in ["Mean coverage", "Percent AT dropout", "Percent GC dropout"]
        }
        b = {
            "number of " + k: i for i, k in enumerate(["SV", "SNVs", "CNAs", "indels"])
        }
        g = {"Selected_Mutation_status": "Mutated", "SBS9": 0.4}
        t = {
            "Tumour_tel_content_TelomereHunter": 1.0,
            "Normal_tel_content_TelomereHunter": 2.0,
        }
        x, _ = joins.uk_values(t, b, g, a)
        t["Telomere_length_tumour_telomerecat"] = 99.0
        xx, _ = joins.uk_values(t, b, g, a)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_allclose(x[-3:-1], np.log1p([3.0, 2.0]))

    def test_external_solver(self):
        data = s.design(sample(), "main")
        w = np.ones(len(data[1]))
        self.assertAlmostEqual(s.calibrate(data), audit.estimate(data, w))
        v, _ = audit.validate(data, w, 2.0)
        r = s.summarize(data, 2.0)
        np.testing.assert_allclose(v, [r[k][0] for k in ("fixed", "local", "vs_local")])
        self.assertGreater(v[0], 80)

    def test_curve(self):
        x, y, z, g, _ = data = s.design(sample(), "main")
        _, (a, b) = audit.validate(data, np.ones(len(y)), 1.0)
        for f in [0, 1, 3]:
            errors = []
            for i, t in enumerate(s.folds(g, 55401)):
                p, _ = audit.tune(
                    x, np.stack([y, z], axis=1), np.ones(len(y)), ~t, 55402 + i, g
                )
                errors.extend(
                    zip(
                        p[:, 0] - y[t],
                        p[:, 0] - f * p[:, 1] - y[t] + f * z[t],
                        strict=True,
                    )
                )
            c, d = np.mean(np.square(errors), axis=0)
            self.assertAlmostEqual(f * a - f * f * b, 100 * (1 - d / c))

    def test_frozen(self):
        a, b = sample(), sample(50)
        v = audit.frozen(a, b)
        self.assertGreater(v["raw"][0], 85)
        b["y"] += 10
        u = audit.frozen(a, b)
        np.testing.assert_allclose(np.array(u["bias"]) - v["bias"], -10)
        np.testing.assert_allclose(v["centered"], u["centered"])

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / next(iter(sources.FILES))).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                sources.verify(p, False)
        self.assertFalse(replay.same({"x": 2.4}, {"x": 2.1}))

    def test_display_and_archive(self):
        d = replay.check()
        self.assertFalse(d["results"]["passed"])
        self.assertFalse(d["signature"]["ahead"])
        self.assertLess(d["audit"]["full_transfer"]["spain_to_uk"]["raw"][0], 0)
