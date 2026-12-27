import hashlib
import unittest

import numpy as np

from biotwinbench.simulators import telomere_genetics as model
from studies.telomere.genetics import evaluate as ev
from studies.telomere.genetics import sources as src


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.g = np.arange(50) % 5
        self.a = (
            rng.normal(size=50),
            rng.normal(size=50),
            self.g * 0.8,
            rng.normal(size=50),
            0.5 + rng.random(50),
            self.g,
        )

    def test_locked(self):
        self.assertEqual(
            hashlib.sha256((ev.ROOT / "PLAN.md").read_bytes()).hexdigest(),
            "ab15bf9b3ede8f147e58bbd2fcb4c01cb38ef4f5ce42fb55f8d6bc2c3ca62418",
        )

    def test_cutoff(self):
        d = np.array([1.99, 2, 3])
        self.assertTrue(np.allclose(model.observe(10, 2, d < 2), [10, 6, 6]))

    def test_unchanged_withheld(self):
        a = model.predict(*self.a)
        *x, y, s, g = self.a
        b = model.predict(*x, y + 100 * (g == 2), s, g)
        for k in a:
            np.testing.assert_allclose(a[k][g == 2], b[k][g == 2])

    def test_orientation(self):
        *_, y, s, g = self.a
        flip = np.where(np.arange(len(g)) % 2, 1, -1)
        a, b, d = self.a[:3]
        pred = model.predict(a, b, d, y, s, g)
        alt = model.predict(a * flip, b * flip, d, y * flip, s, g)
        for k in pred:
            np.testing.assert_allclose(pred[k] * flip, alt[k], atol=1e-10)

    def test_shuffle(self):
        a = model.predict(*self.a)
        b = ev.shuffled(*self.a, self.g, 99)
        self.assertEqual(
            ev.summaries(a, *self.a[3:5])["position"]["loss"], b["observed"]
        )

    def test_recode(self):
        r = ("TelSeq", 5, 27, None, "A", "T")
        self.assertEqual(
            src.align(r, {"5:27:T:A": (0.25, 2.0, 0.3)}), (0.75, -2.0, 0.3)
        )
        self.assertEqual(src.align(r, {"5:27:A:T": (0.25, 2.0, 0.3)}), (0.25, 2.0, 0.3))
        self.assertIsNone(src.align(r, {"5:27:A:G": (0.25, 2.0, 0.3)}))
        with self.assertRaises(ValueError):
            src.align(r, {"5:27:T:A": (0.25, 2.0, 0.3), "5:27:A:T": (0.25, 2.0, 0.3)})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            model.predict(*self.a[:4], np.zeros(len(self.g)), self.g)

    def test_paired(self):
        a = np.arange(50) + 1
        self.assertEqual(
            ev.paired({"position": a, "joint": 2 * a}, self.g)["joint"],
            {"gain": 50.0, "interval": [50.0, 50.0], "worst_omission": 50.0},
        )


class Warnings(unittest.TestCase):
    def test_cutoff(self):
        self.assertTrue(model.disagreement(-0.06, -0.009, 0.0041, 0.0042))
        self.assertFalse(model.disagreement(0.1, 0.087, 0.002, 0.002))
        self.assertFalse(model.disagreement(0.0, 2.0, 0.3, 0.4))

    def test_robust_heldout(self):
        rng = np.random.default_rng(193)
        n = 90
        groups = np.arange(n) % 5
        x, q, y = rng.normal(size=(3, n))
        s = np.ones(n)

        def simulate(target):
            return model.alternatives(
                (x + q) / 2, np.abs(x - q) > 1, x, q, target, s, groups
            )

        original = simulate(y)
        changed = simulate(y + 500 * (groups == 0))
        for k, p in original.items():
            np.testing.assert_allclose(changed[k][groups == 0], p[groups == 0])
        self.assertTrue(np.all(original["screen"][np.abs(x - q) > 1] == 0))

    def test_independent_gls(self):
        import json

        from studies.telomere.genetics import replay

        data, _ = replay.unpack(json.loads((ev.ROOT / "summary.json").read_text()))
        panel, _ = src.panel(data, "TelSeq")
        self.assertEqual(len(panel), 117)

        def x(r):
            return r["seq"] if r["distance"] < 2 else (r["seq"] + r["pcr"]) / 2

        def mse_term(r):
            t = [a for a in panel if a["chrom"] != r["chrom"]]
            slope = sum(x(a) * a["y"] / a["se"] ** 2 for a in t) / sum(
                (x(a) / a["se"]) ** 2 for a in t
            )
            return ((r["y"] - slope * x(r)) / r["se"]) ** 2

        loss = [mse_term(r) for r in panel]
        self.assertAlmostEqual(sum(loss) / len(panel), 3.4184301, places=6)
        self.assertAlmostEqual(max(loss) / sum(loss), 0.550860108, places=6)
        self.assertEqual([r["gene"] for r in panel if r["seq"] * r["y"] < 0], ["DOC2B"])

    def test_common_site_audit(self):
        import json

        from studies.telomere.genetics import discordance, replay

        data, groups = replay.unpack(json.loads((ev.ROOT / "summary.json").read_text()))
        audit = discordance.context(data, groups)
        for name, rank in (("EUR", 1), ("AFR", 1), ("AMR", 4)):
            stats = audit[name]["common"]
            self.assertEqual(stats["n"], 98)
            self.assertEqual(stats["direct"]["rank"], rank)
            self.assertEqual(stats["scaled"]["rank"], rank)
        missing = discordance.exact(data, groups["AMR"][0])
        self.assertIsNone(missing["TERC"])
        self.assertIsNone(missing["STN1"])
