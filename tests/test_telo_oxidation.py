import csv
import io
import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import isotonic_regression

from biotwinbench.simulators import telomere_oxidation as m
from studies.telomere.oxidation import audit, ceiling, evaluate, replay, sources


def panel():
    rng = np.random.default_rng(29)
    n = 100

    def x(col):
        return rng.normal(size=(n, col))

    context = x(7)
    context[:, 4] = np.arange(n) % 2
    return m.Panel(context, x(7), x(4), x(2), x(7), np.repeat(np.arange(n // 4), 4))


def tables():
    out = {}
    for k in sources.HASHES:
        row = dict.fromkeys((*sources.COMMON.split(), *sources.FIELDS[k]), "1")
        row.update(tr="Control", sex="1" if k == "nfyh8" else "male")
        for v in ("ageday_at3", "ageday_ht3", "ageday_st3"):
            if v in row:
                row[v] = "100"
        out[k] = {"1": row}
    return out


class Oxidation(unittest.TestCase):
    def test_join(self):
        t = tables()
        p, meta = sources.parse(t)
        self.assertEqual(meta["gap_days"], [99] * 3)
        self.assertEqual(p.start.shape, (1, 7))
        t["nfyh8"]["1"]["sex"] = "0"
        with self.assertRaises(ValueError):
            sources.parse(t)

    def test_late_inputs(self):
        t = tables()
        t["nfyh8"]["1"]["ageday_ut2"] = t["84dhz"]["1"]["ageday_ut2"] = "100"
        with self.assertRaises(ValueError):
            sources.parse(t)

    def test_filter(self):
        t = tables()["nfyh8"]["1"]
        s = io.StringIO()
        wr = csv.DictWriter(s, fieldnames=[*t, "other"])
        wr.writeheader()
        wr.writerows([t, t, {**t, "dataid": "3", "other": "unused"}])
        result = sources.read(io.StringIO(s.getvalue()), "nfyh8")
        self.assertEqual(list(result), ["3"])
        self.assertNotIn("other", result["3"])

    def test_split(self):
        p = panel()
        f = m.split(p.blocks, 12, 5)
        self.assertTrue(np.all(f[::4] == f[3::4]))
        with self.assertRaises(ValueError):
            m.forecast(p, np.arange(49), np.arange(49, 100), "base")

    def test_direction(self):
        x = panel().context
        for sign in [1, -1]:
            response = x[:, -1:] * sign
            b = m.path(x, response, True)
            self.assertTrue((b[:, -1] <= 0).all())
            if sign > 0:
                np.testing.assert_allclose(b[:, :-1], m.path(x[:, :-1], response))
                np.testing.assert_equal(b[:, -1], 0)

    def test_holdout(self):
        p = panel()
        train, test = np.arange(80), np.arange(80, 100)
        other = replace(p, change=p.change.copy(), oxidation=p.oxidation.copy())
        other.change[test] += 9
        other.oxidation[test[1:]] *= 20
        for k in ("base", "free", "joint", "markers2", "six_both"):
            a, b, t = m.forecast(p, train, test, k)
            d, e, u = m.forecast(other, train, test, k)
            np.testing.assert_allclose(b, e)
            np.testing.assert_allclose(a[0], d[0])
            np.testing.assert_array_equal(t, u)

    def test_joint(self):
        p = panel()
        r = m.indexes(np.ones((8, 7)))
        np.testing.assert_equal(r[:, 2], 1.5)
        self.assertEqual(len(m.ORDERS), 35)
        self.assertEqual(m.design(p, np.arange(70), "six_ox").shape, (100, 17))
        with self.assertRaises(ValueError):
            m.indexes(p.signals, (0, 0, 1, 2))

    def test_corrected(self):
        p = panel()
        x, y, correction = ceiling.corrected(p, 0.5)
        self.assertEqual(x.shape, (100, 2))
        self.assertEqual(y.shape, correction.shape)
        self.assertTrue(np.isfinite(correction).all())

    def test_both_arms(self):
        p = panel()
        actual = evaluate.assemble(p, ("joint",), arm=0)
        self.assertEqual(actual[0]["joint"].shape, (50, 1))
        self.assertTrue((p.arm[actual[1]] == 0).all())

    def test_projection(self):
        rng = np.random.default_rng(577)
        y = rng.normal(size=(18, 26))
        for k in (1, 3, 10, 13):
            z = y.copy()
            z[:, :k] = z[:, :k].mean(1, keepdims=True)
            z[:, -k:] = z[:, -k:].mean(1, keepdims=True)
            scores = [
                ceiling.reduction(a, isotonic_regression(b, increasing=False).x)
                for a, b in zip(y, z, strict=True)
            ]
            np.testing.assert_allclose(audit.hull(y, k), scores, atol=1e-10)

    def test_ties(self):
        x = np.array([[1, 4], [2, 3], [3, 2], [4, 1]])
        self.assertEqual(len(list(ceiling.orders(x))), 2)
        _, z = ceiling.curve([1, 1, 2], [4, 2, 1])
        np.testing.assert_equal(z, [3, 1])
        with self.assertRaises(ValueError):
            list(ceiling.orders(np.vstack([x, x])))

    def test_exact(self):
        rng = np.random.default_rng(7)
        x = rng.integers(1, 1_000_000, (30, 2))
        y = rng.normal(size=len(x))
        v = list(ceiling.orders(x))
        np.testing.assert_array_equal(v, list(audit.events(x)))
        n, (peak, _) = ceiling.upper(x, y)
        self.assertEqual(n, len(v))
        self.assertAlmostEqual(audit.maxima(x, y)["gains"]["1"], peak, 10)
        self.assertLessEqual(max(ceiling.grid(x, y)), peak + 1e-10)

    def test_svd(self):
        audit.independent(panel())

    def test_archive(self):
        replay.verify()
