"""Synthetic tests for transfer and calibration. No network or participant data."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from biotwinbench.simulators import telomere_clocks as m
from studies.telomere.clocks import cells, check, demo, evaluate, replay, shift, sources


class Methods(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(77)
        self.x = self.r.normal(size=(120, 19))
        self.x[:, 0] = self.r.uniform(50, 84, 120)
        self.x[:, 1] = np.arange(120) % 2
        self.y = self.r.integers(2, size=120)
        self.g = np.arange(120) // 2
        self.s = sources.Survey(
            self.x, self.y, np.ones(120), self.g // 2, self.g % 2 + 1
        )
        self.f = m.groups(self.g)
        self.p = sources.Visit(
            np.column_stack([self.x[:, :2], self.r.uniform(6, 10, 120)]),
            self.x[:, 7:12],
            self.r.normal(size=(120, 4)),
            self.r.normal(size=(120, 4)),
            self.g,
        )

    def test_logistic_optimum(self):
        fit = m.fit(self.x, self.y, "TC", "plain", 0.1)
        z = (m.design(self.x, "TC") - fit.center) / fit.sd
        residual = fit.predict(self.x) - self.y
        self.assertAlmostEqual(residual.sum(), 0)
        assert_allclose(z.T @ residual / len(z), -0.1 * fit.coef[1:], atol=1e-9)

    def test_distinct_assays(self):
        with self.assertRaises(ValueError):
            m.design(self.x, "GC")
        for code, cols in [
            ("G", [11]),
            ("T", [7]),
            ("C", [8, 9, 10, 11]),
            ("D", [12]),
            ("B", list(range(13, 19))),
        ]:
            assert_array_equal(m.design(self.x, code)[:, 9:], self.x[:, cols])

    def test_refitting(self):
        x = self.x.copy()
        x[:, 7] *= -50
        for kind in ["plain", "rich"]:
            pred = m.train(x, self.y, self.f, "C", kind)[0].predict(x)
            assert_allclose(
                pred, m.train(self.x, self.y, self.f, "C", kind)[0].predict(self.x)
            )

    def test_groups(self):
        assert_array_equal(self.f[::2], self.f[1::2])
        with self.assertRaises(ValueError):
            m.groups([0] * 9)

    def test_survey_sampling(self):
        for w in (
            cells.rescale(self.s, self.r),
            evaluate.us_weights(self.s, 200, self.r),
        ):
            assert_array_equal(w[:, ::2], w[:, 1::2])
            assert_allclose(w.reshape(len(w), 30, 4).sum(2), 4)

    def test_adjustment(self):
        tr = self.f != 0
        h = m.age_terms(self.x)
        vals = self.x[:, 7:12]
        z = m.residuals(self.x, vals, tr)
        assert_allclose(z[tr].T @ h[tr], 0, atol=1e-10)
        assert_allclose(z[tr].std(0), 1)
        x = vals.copy()
        x[~tr] += 50
        assert_allclose(m.residuals(self.x, x, tr)[tr], z[tr])

    def test_no_sweden_leak(self):
        axis = m.directions(self.x, self.y)
        alt = self.p.y.copy()
        alt[self.f == 1] += 150
        for q in (False, True):
            a = m.forecast(self.p, axis, q)
            b = m.forecast(self.p._replace(y=alt), axis, q)
            self.assertEqual(
                set(a),
                {
                    "history",
                    "combined",
                    "clock",
                    "ts",
                    "ratio",
                    "both",
                    "clocks",
                    "grim",
                },
            )
            for k in a:
                assert_allclose(a[k][self.f == 1], b[k][self.f == 1])

    def test_telomere_own_present(self):
        p = self.p._replace(history=self.p.blood[:, :1], y=self.p.y[:, :1])
        axis = m.directions(self.x, self.y)
        a = m.inputs(p, axis, self.f != 0, False)
        self.assertNotIn("combined", a)
        for x in a.values():
            assert_allclose(x[:, 5], p.blood[:, 0])

    def test_clock_interpretation(self):
        axis = m.directions(self.x, self.y)
        h, z, _ = shift.inputs(self.s)
        c, t, _, _ = m.adjusted(h, z[:, :4], z[:, 4], np.ones(len(h), bool))
        beta = m.marker_rules(c, t)
        assert_allclose(axis["ratio"], beta["all"])
        self.assertAlmostEqual(beta["01"][0], check.compute(self.s))

    def test_calibration_frequency(self):
        z, v, _ = shift.inputs(self.s)
        h = np.column_stack([np.ones(len(v)), z])
        w = self.r.integers(0, 4, size=(3, len(v)))
        coef, sd, slope, beta = shift.calibrate(h, v, w)
        for i, row in enumerate(w):
            ids = np.repeat(np.arange(len(v)), row)
            a = v[ids]
            fit = np.linalg.lstsq(h[ids], a, rcond=None)[0]
            residual = a - h[ids] @ fit
            assert_allclose(fit, coef[i])
            assert_allclose(residual.std(0), sd[i])
            r = residual / residual.std(0)
            model = m.marker_rules(r[:, :4], r[:, 4])
            assert_allclose(model["all"], beta[i, :, 0])
            self.assertAlmostEqual(model["01"][0], slope[i])

    def test_shift_hidden_target(self):
        z, v, _ = shift.inputs(self.s)
        h = np.column_stack([np.ones(len(z)), z])

        def forecast():
            return shift.forecasts(h, v, np.ones((1, len(z))), self.f, np.array([0.24]))

        a = forecast()
        v[self.f == 1, -1] = np.nan
        b = forecast()
        for k in a:
            assert_allclose(a[k][:, self.f == 1], b[k][:, self.f == 1])

    def test_shift_formula(self):
        z, v, _ = shift.inputs(self.s)
        h = np.column_stack([np.ones(len(z)), z])
        fold = m.groups(self.s.strata * 100 + self.s.unit)
        p = shift.forecasts(h, v, np.ones((1, len(v))), fold, np.array([0.15]))
        base = p["age"][0]
        delta = p["imported"][0] - base
        y = v[:, 4]
        curve = shift.components(base, base + delta, y)
        own = check.compute(self.s, 0.15)
        self.assertAlmostEqual(own[0], curve["linear"] - curve["quadratic"])
        self.assertAlmostEqual(own[1], curve["best_possible"])
        for alpha in (0, 0.25, 1.0, 1.5, curve["best_multiplier"]):
            g = evaluate.gain(
                np.sum((base + alpha * delta - y) ** 2), np.sum((base - y) ** 2)
            )
            self.assertAlmostEqual(
                g, alpha * (curve["linear"] - alpha * curve["quadratic"])
            )
            self.assertLessEqual(g, curve["best_possible"] + 1e-10)

    def test_pin(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "DEMO.xpt").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                sources.verify(temp)

    def test_archive(self):
        d = json.loads((demo.HERE / "results.json").read_text())
        self.assertTrue(replay.matches(d, d))
        self.assertFalse(replay.matches(1, True))
        self.assertFalse(replay.matches([1.0], [1.01]))
        self.assertFalse(any(d["criteria"].values()))

    def test_demo(self):
        html = demo.render()
        self.assertEqual(html, (demo.HERE / "demo.html").read_text())
        self.assertNotIn("@@", html)
        self.assertEqual(html.count('class="dot"'), 3)
