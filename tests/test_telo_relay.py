"""Check the held-pair certificate against ordinary regression on synthetic data."""

import json
import unittest
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from biotwinbench.simulators import telomere_relay as m
from studies.telomere.relay import sources, view
from studies.telomere.relay.replay import HERE


def explicit(values, ages, kind="linear"):
    errors = []
    for i in range(len(values)):
        use = np.arange(len(values)) != i
        y = values[use].ravel()
        a = m.HALF * y.mean()
        design = [np.ones(ages.size), ages.ravel()]
        if kind == "quadratic":
            design.append(ages.ravel() ** 2)
        if kind == "hinge60":
            design.append(np.maximum(ages.ravel() - 60, 0))
        x = np.column_stack(design)
        train = np.repeat(use, 2)
        h = np.tile([1, -1], len(values) - 1)
        predictions = []
        for shift in [0, a]:
            beta = np.linalg.lstsq(x[train], y - shift * h, rcond=None)[0]
            pred = x[~train] @ beta + shift * np.array([1, -1])
            predictions.append(np.mean((pred - values[i]) ** 2))
        errors.append(predictions)
    return np.mean(errors, axis=0)


class Certificate(unittest.TestCase):
    def test_all_four_hundred_assignments(self):
        y = np.column_stack([np.linspace(0.92, 1.08, 6), np.linspace(0.35, 0.25, 6)])
        d = np.array([20.0, 72.0] * 3)
        r = d + 1
        bounds = m.press_limits(y, d, r)
        self.assertGreater(bounds["percent_floor"], 0)
        orders = sorted(set(permutations(d)))
        for left, right in product(orders, repeat=2):
            ages = np.column_stack((left, np.array(right) + 1))
            base, link = explicit(y, ages)
            self.assertGreaterEqual(base - link, bounds["absolute_gain_floor"])
            self.assertGreaterEqual(m.gain(base, link), bounds["percent_floor"])

    def test_nonlinear_bases_and_perturbation(self):
        rng = np.random.default_rng(150)
        d = np.linspace(23, 83, 14)
        r = d[::-1] - 2
        y = rng.normal([0.95, 0.36], [0.11, 0.06], size=(14, 2))
        result = m.press_limits(y, d, r)
        for _ in range(30):
            age = np.column_stack((rng.permutation(d), rng.permutation(r)))
            base, linked = explicit(y + rng.uniform(-0.001, 0.001, y.shape), age)
            self.assertGreaterEqual(base - linked, result["perturbed_absolute_floor"])
            for kind, (diff, percent) in result["age_bases"].items():
                base, linked = explicit(y, age, kind)
                self.assertGreaterEqual(base - linked, diff)
                if percent is not None:
                    self.assertGreaterEqual(m.gain(base, linked), percent)
            yd = np.delete(y, rng.integers(14), 0)
            ages = np.delete(age, rng.integers(14), 0)
            old, new = explicit(yd, ages)
            if result["delete_floor"] is not None:
                self.assertGreaterEqual(m.gain(old, new), result["delete_floor"])

    def test_symmetry_and_fail_closed(self):
        y = np.column_stack([np.arange(1, 10), np.arange(2, 11)])
        a = np.arange(9.0) + 56
        self.assertIsNone(m.press_limits(y, a, a)["percent_floor"])
        with self.assertRaises(ValueError):
            m.age_bound(a * 0, a * 0, 0.9, 1.1)
        with self.assertRaises(ValueError):
            m.age_bound(a, a[:-1], 0.9, 1.1)
        with self.assertRaises(ValueError):
            m.age_bound(a, a, 0.9, 1.1, "invalid")
        with self.assertRaises(ValueError):
            m.press_limits(y * 0, a, a)

    def test_pooled_cone(self):
        rng = np.random.default_rng(67)
        for _ in range(80):
            age = rng.integers(20, 50, 32)
            role = np.repeat([1.0, -1.0], 16)
            values = rng.normal(2 + 0.6 * role, 0.4)
            q = m.ceiling(age[:16], age[16:], "integer")
            floor = m.benefit(values.reshape(2, -1).T, q)
            _, fit, j = m.projected(age, values)
            old = np.mean((values - fit[j]) ** 2)
            new = np.mean((values - fit[j] - role * m.HALF * values.mean()) ** 2)
            if floor is not None:
                self.assertGreaterEqual(m.gain(old, new) + 1e-9, floor)

    def test_all_tie_breaks(self):
        d, r = np.array([35, 37, 37.0]), np.array([35, 37, 41.0])
        h = np.repeat([1.0, -1.0], 3)
        age = np.r_[d, r]
        best = max(
            np.std(m.pava(h[list(o)], np.ones(6)))
            for o in permutations(range(6))
            if np.all(np.diff(age[list(o)]) >= 0)
        )
        self.assertAlmostEqual(m.ceiling(d, r, "ties"), best)


class Models(unittest.TestCase):
    def test_no_leakage_including_all_copies(self):
        w = np.array([4, 1, 1, 0, 1, 2])
        rng = np.random.default_rng(31)
        x, y = rng.standard_normal((2, 1, 6))
        f = m.Folds(w)
        for i in range(6):
            other = y.copy()
            other[0, i] += 99
            for aux in [(), (x**2,)]:
                self.assertEqual(
                    f.transfer(x, y, *aux)[0][0, i], f.transfer(x, other, *aux)[0][0, i]
                )
            self.assertEqual(f.fit(y, x)[0, i], f.fit(other, x)[0, i])

    def test_ridge_against_explicit_training(self):
        rng = np.random.default_rng(21)
        d, o, y, e = rng.standard_normal((4, 9))
        a = np.column_stack([d, o, y, e])
        w = np.array([1, 2, 0, 0, 1, 1, 2, 2, 1])
        get = m.cord_errors(a, np.ones(len(w)), w)["role"].item()
        x = np.column_stack([(d + o) / 2, abs(d - o), e, (d - o) / 2])
        residual = []
        for i in range(9):
            train = np.repeat(np.arange(9), w)
            train = train[train != i]
            z = (x - x[train].mean(0)) / x[train].std(0)
            b = np.linalg.solve(
                z[train].T @ z[train] + np.eye(4),
                z[train].T @ (y[train] - y[train].mean()),
            )
            residual.append(y[i] - y[train].mean() - z[i] @ b)
        self.assertAlmostEqual(get, np.sqrt(np.average(np.square(residual), weights=w)))

    def test_role_direction_and_unordered_inputs(self):
        x = np.random.default_rng(7).normal(size=(7, 3))
        w = np.ones(7)
        first = m.cord_errors(x, w, w)
        flipped = m.cord_errors(x[:, [1, 0, 2]], -w, w)
        for k in ("role", "unordered", "dose"):
            np.testing.assert_allclose(first[k], flipped[k])
        np.testing.assert_allclose(first["other"], flipped["dominant"])
        with self.assertRaises(ValueError):
            m.cord_errors(x, w * 0, w)

    def test_empty_and_constant(self):
        with self.assertRaises(ValueError):
            m.counts(2, np.random.default_rng(2))
        with self.assertRaises(ValueError):
            m.Folds([1, 0, 0])
        f = m.Folds(np.ones(5))
        y = np.arange(5.0)[None]
        np.testing.assert_allclose(f.fit(y, y * 0), f.average(y))
        np.testing.assert_allclose(f.transfer(y * 0, y)[0], f.average(y))

    def test_delivery_and_cache(self):
        with TemporaryDirectory() as d:
            Path(d, "source").write_text("wrong")
            with self.assertRaises(ValueError):
                sources.verify(d, False, {"source": ("", "changed")})
        with self.assertRaises(ValueError):
            sources.verify(HERE)
        t = json.loads((HERE / "results.json").read_text())
        self.assertFalse(any(v["passed"] for v in t["cord"]["days"].values()))
        self.assertEqual(t["chromosome"]["observed"]["above"], 10)
        self.assertLess(t["press"]["blood"]["shift_vs_learned"], 0)
        self.assertGreater(t["press"]["swiss"]["delete_floor"], 0)
        view.check()
