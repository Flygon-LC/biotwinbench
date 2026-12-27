"""End-level folds checked against literal refitting and enumeration."""

import json
import unittest
from hashlib import sha256
from itertools import product

import numpy as np

from biotwinbench.simulators.telomere_damage import (
    fit,
    project,
    resampled_fit,
    susceptibility,
    z,
)
from studies.telomere.damage import audit, robust, sources, view


def literal(a, y, target, weights):
    pred = []
    for j in range(len(y)):
        idx = np.repeat(np.arange(len(y)), np.repeat(weights, 2))
        idx = idx[idx // 2 != j // 2]
        t = a[idx]
        scale = t.std(0)
        scale[scale < 1e-10] = 1
        x = (t - t.mean(0)) / scale
        design = np.vstack([x, np.sqrt(0.3 * len(idx)) * np.eye(a.shape[1])])
        label = np.r_[y[idx] - y[idx].mean(), np.zeros(a.shape[1])]
        pred.append(
            y[idx].mean()
            + (target[j] - t.mean(0))
            / scale
            @ np.linalg.lstsq(design, label, rcond=None)[0]
        )
    return np.array(pred)


class TestDamage(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((sources.HERE / "profiles.json").read_text())
        self.result = json.loads((sources.HERE / "results.json").read_text())
        self.more = json.loads((sources.HERE / "robust.json").read_text())
        self.x, self.l, self.s, self.zou = [
            np.asarray(self.data[k], float)
            for k in ("controls", "length", "signal", "zou")
        ]
        self.s /= 12.8

    def test_plans(self):
        for f, h in {
            **sources.PINS,
            "ROBUST.md": robust.PLAN,
            "AUDIT.md": audit.PLAN,
        }.items():
            self.assertEqual(sha256((sources.HERE / f).read_bytes()).hexdigest(), h)
        self.assertEqual(len(set(self.data["arms"])), 34)
        self.assertEqual(self.data["arms"], sources.ARMS)

    def test_all_real_predictions(self):
        for i, name in enumerate(["BJ", "MRC5"]):
            r = self.result["primary"][name]
            weights = np.ones(17, int)
            x = self.x
            src = np.column_stack([x, z(self.l[1 - i])])
            dest = np.column_stack([x, z(self.l[i])])
            for k, train, test in [
                ("linked", src, dest),
                ("control", x, x),
                ("other", src, src),
            ]:
                v = literal(train, self.s[1 - i], test, weights)
                np.testing.assert_allclose(v, r["predictions"][k], rtol=0, atol=5.1e-8)
                self.assertAlmostEqual(np.mean((v - self.s[i]) ** 2), r["mse"][k], 6)

    def test_both_arms_held_out(self):
        f = fit(self.x, self.s[0], self.x)[0]
        self.s[0, 6:8] += 1000
        g = fit(self.x, self.s[0], self.x)[0]
        np.testing.assert_allclose(f[6:8], g[6:8])
        self.assertNotAlmostEqual(f[0], g[0])

    def test_weighted_refit(self):
        weights = np.arange(17)[None, :] % 4
        v = resampled_fit(self.x, self.s[0], weights)
        np.testing.assert_allclose(v[0], literal(self.x, self.s[0], self.x, weights[0]))

    def test_perturbed_profile(self):
        y = self.s[0]
        p, slopes = project(self.x, y, *self.l)
        index = np.arange(34).reshape(-1, 2)[::-1].ravel()
        changed = project(self.x, y, self.l[0], self.l[1][index])[0]
        expected = p["linked"] + slopes * (z(self.l[1])[index] - z(self.l[1]))
        np.testing.assert_allclose(expected, changed["linked"])

    def test_tail(self):
        x = susceptibility(np.arange(20))
        self.assertTrue(np.all((x > 0) & (x < 1)))
        self.assertTrue(np.all(np.diff(x) < 0))

    def test_malformed(self):
        with self.assertRaises(ValueError):
            fit(self.x, self.s[0, :-1], self.x)
        with self.assertRaises(ValueError):
            fit(self.x[:-1], self.s[0, :-1], self.x[:-1])
        with self.assertRaises(ValueError):
            z(np.ones(5))
        with self.assertRaises(ValueError):
            resampled_fit(self.x, self.s[0], np.zeros((2, 17)))
        self.x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit(self.x, self.s[0], self.x)

    def test_error_box(self):
        for pair in [np.array([[2, 3], [2, 1]]), np.array([[1, 5], [3, 3]])]:
            rates = np.array([[2, 1], [1, 1]])
            answer = audit.attainable(pair, rates, 1)
            delta = []
            for shifts in product(range(-1, 2), repeat=4):
                a, b, c, d = pair.ravel() + shifts
                for e, f in rates:
                    delta.append(
                        0.5 * np.sign(e - f) * (np.sign(b - a) - np.sign(d - c))
                    )
            self.assertEqual(answer["difference"], [min(delta), max(delta)])

    def test_order_from_raw(self):
        rate = np.diff(self.zou[0].reshape(-1, 2), axis=1).ravel()
        for i, correct in enumerate([14, 7]):
            lengths = np.diff(self.l[i].reshape(-1, 2), axis=1).ravel()
            scores = np.where(
                rate * lengths < 0, 1, np.where(rate * lengths > 0, 0, 0.5)
            )
            self.assertEqual(scores.sum(), correct)
            np.testing.assert_equal(
                scores,
                np.array(self.more["order"]["Zou"]["votes"][["shorter", "other"][i]]),
            )

    def test_negative_findings(self):
        self.assertFalse(any(v["pass"] for v in self.result["primary"].values()))
        self.assertLess(self.more["zou"]["boot"][0], 0)
        self.assertGreater(
            self.more["zou"]["mse"]["linked"], self.more["zou"]["mse"]["ols"]
        )

    def test_selected(self):
        r = json.loads((sources.HERE / "audit.json").read_text())
        self.assertEqual(r["bounds"]["2"]["difference"][0], 3)
        self.assertLess(r["selected"]["17p"], 1)
        self.assertGreater(r["selected"]["6p"], 25)

    def test_view(self):
        html = view.render()
        self.assertEqual(html, (sources.HERE / "demo.html").read_text())
        self.assertEqual(html.count('class="tile '), 68)
        self.assertEqual(html.count("<article>"), 4)
