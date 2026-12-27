import unittest
from dataclasses import replace

import numpy as np

from biotwinbench.simulators import telomere_somatic as sim
from studies.telomere.somatic.sources import select


def example():
    rng = np.random.default_rng(104)
    a = np.repeat(np.arange(20), [1, 2, 3, 4] * 5)
    rng.shuffle(a)
    n = len(a)
    return sim.Series(
        a,
        rng.uniform(52, 90, n),
        rng.uniform(3, 16, n),
        rng.integers(4, size=n),
        rng.uniform(0.02, 0.18, n),
        rng.uniform(0.001, 0.4, n),
    )


class Check(unittest.TestCase):
    def setUp(self):
        self.a = example()
        self.trait = np.arange(4) * 0.5

    def test_block_cv(self):
        a = self.a
        w = sim.Weights(a)
        z = w.get(np.arange(w.n) % 5)
        y = sim.odds(a.end) - sim.odds(a.start)
        for k in sim.MODELS:
            x = a.features(self.trait, k)
            reg = np.eye(x.shape[1])
            reg[0, 0] = 0

            def solve(s, p, x=x, reg=reg):
                return np.linalg.solve((x.T * s) @ x + p * reg, (x.T * s) @ y)

            def err(p, x=x, solve=solve):
                total = 0
                for i in w.people:
                    keep = a.person != i
                    total += z[~keep] @ (
                        (y[~keep] - x[~keep] @ solve(z * keep, p)) ** 2
                    )
                return total

            best = min(sim.GRID, key=err)
            b, p = sim.fit(x, y, z, w.blocks)
            if k != "drift":
                self.assertEqual(p, best)
            np.testing.assert_allclose(b, solve(z, best), atol=1e-10)

    def test_no_labels(self):
        a = self.a
        b = replace(a, end=1 - a.end)
        r = sim.Transfer(a, b, self.trait)
        p, k = r.predict()
        q, l = sim.Transfer(a, a, self.trait).predict()
        self.assertEqual(k, l)
        for key in p:
            np.testing.assert_array_equal(p[key], q[key])

    def test_selection(self):
        v = [
            {
                ("X", 1): {
                    60: (0.03, 500, 0.03),
                    61: (0.8, 500, 0.8),
                    64: (0.01, 50, 0.012),
                    66: (0.02, 600, 0.03),
                },
                ("X", 2): {62: (0.12, 400, 0.13), 70: (0.3, 400, 0.3)},
            }
        ]
        z = select(v, ("X",))
        self.assertEqual(z.end.tolist(), [0.02])
        self.assertEqual(select(v, ("X",), first=True).end.tolist(), [0.01])
        self.assertEqual(select(v, ("X",), recount=True).end.tolist(), [0.03])

    def test_repeat(self):
        a = replace(self.a, start=np.ones(50) * 0.05, end=np.ones(50) * 0.05)
        t = sim.Transfer(a, a, self.trait)
        self.assertTrue(all(v == 0 for v in t.scores(t.predict()[0]).values()))

    def test_person_weights(self):
        w = sim.Weights(self.a)
        np.testing.assert_allclose(np.bincount(w.index, weights=w.get()), 1 / w.n)
        with self.assertRaises(ValueError):
            w.get(np.zeros(w.n))

    def test_value_bounds(self):
        with self.assertRaises(ValueError):
            replace(self.a, gap=-self.a.gap)
        with self.assertRaises(ValueError):
            replace(self.a, group=-self.a.group - 1)
        with self.assertRaises(ValueError):
            replace(self.a, start=self.a.start + 1)

    def test_later_labels_do_not_affect_serial_forecasts(self):
        a = sim.History(**vars(self.a), past=self.a.start * 0.9, elapsed=self.a.gap / 3)
        models = ["serial", "serial_linked"]
        p, t = sim.Transfer(a, a, self.trait).predict(models=models)
        q, u = sim.Transfer(a, replace(a, end=a.end * 0), self.trait).predict(
            models=models
        )
        self.assertEqual(t, u)
        for k in p:
            np.testing.assert_array_equal(p[k], q[k])
        with self.assertRaises(ValueError):
            replace(a, elapsed=-a.elapsed)

    def test_no_spurious_prior(self):
        t = sim.Transfer(self.a, self.a, np.zeros_like(self.trait))
        p, _ = t.predict()
        np.testing.assert_allclose(p["group"], p["linked"])
        np.testing.assert_allclose(p["proxy"], p["history"])

    def test_reciprocal(self):
        import gzip
        import tempfile
        from pathlib import Path

        from studies.telomere.somatic.alignment import project, validate

        with tempfile.TemporaryDirectory() as tmp:
            f = {name: Path(tmp) / name for name in ("forward", "reverse")}
            for name, seq in [("forward", "4 1 2"), ("reverse", "4 2 1")]:
                data = "chain 100 chr1 30 + 0 10 chr1 30 + 0 11 1\n" + seq + "\n5\n"
                if name == "reverse":
                    data = data.replace("0 11 1", "0 10 1").replace(
                        "0 10 chr", "0 11 chr"
                    )
                f[name].write_bytes(gzip.compress(data.encode()))
            z = project([("chr1", j) for j in (0, 3, 4, 5, 9, 10)], f["forward"])
            self.assertEqual(list(z.values()), [{0}, {3}, set(), {6}, {10}, set()])
            r = {
                "Sample ID": "X",
                "Chromosome": 1,
                "Gene": "Y",
                "WT": "X",
                "MT": "Z",
                "Start": 6,
            }
            self.assertEqual(
                validate([r], [dict(r, Start=7)], f), {"direct": 0, "reciprocal": 1}
            )
            with self.assertRaises(ValueError):
                validate([r], [dict(r, Start=8)], f)

    def test_history_filter(self):
        from studies.telomere.somatic.later import history

        cohort = [
            {
                ("x",): {60: (0.004,), 62: (0.04,), 68: (0.001,), 70: (0.5,)},
                ("y",): {60: (0.006,), 60.2: (0.05,), 72: (0.04,)},
            }
        ]
        a = history(cohort, ("x", "y"))
        self.assertEqual(a.elapsed.tolist(), [2])
        self.assertEqual(a.gap.tolist(), [8])
        self.assertEqual(a.end.tolist(), [0.5])

    def test_count_before_filters(self):
        from studies.telomere.somatic.counts import count

        x = {
            ("a",): {60: (0.02,), 63: (0.4,)},
            ("b",): {60: (0.3,)},
            ("c",): {60: (0.01,), 63: (0.4,)},
            ("d",): {63: (0.3,)},
        }
        self.assertEqual(count(x), 2)

    def test_pair_rules(self):
        from studies.telomere.somatic.counts import pairs

        x = self.a.subset(slice(0, 5))
        x = replace(
            x,
            person=np.array([5, 5, 5, 5, 6]),
            gap=np.array([2, 2, 2, 3, 2]),
            group=np.array([1, 2, 2, 3, 3]),
        )
        self.assertEqual(pairs(x).tolist(), [[0, 0], [0, 0], [1, 2]])
