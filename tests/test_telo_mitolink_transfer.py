"""Tests for calibrated and uncalibrated two-reading forecasts and the interval proof."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("numpy"):
    import numpy as np

    from biotwinbench.simulators import telomere_mitolink as m
    from studies.telomere.mitolink import (
        batch,
        calendar,
        envelope,
        fresh,
        growth,
        rate,
        shift,
    )


def series(k=1):
    t = np.array([0.0, 2.0 + k / 5, 5.0 + k / 3, 10.0])
    d = t * (k + 2) / 10
    return np.column_stack([t, d, 2 - t * 0.02 - d * 0.1, np.sin(t)])


def lab():
    return [(i, series(i)) for i in range(5)] + [(0, series(0.2))]


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Transfer(unittest.TestCase):
    def test_rolling_baseline_ignores_hidden_target(self):
        a = lab()
        before = growth.matrix(a, False, False, True)
        for _, r in a:
            r[1:, 2] += 10
        after = growth.matrix(a, False, False, True)
        np.testing.assert_array_equal(before.x, after.x)
        np.testing.assert_allclose(before.y + 10, after.y)

    def test_no_post_origin_values_in_fixed_forecast(self):
        a = lab()
        b = rate.fixed(a)
        for _, r in a:
            r[2:, 1:] += 500
        v = rate.fixed(a)
        np.testing.assert_array_equal(b.x, v.x)
        first = batch.forecasts(b, b)
        second = batch.forecasts(b, v)
        for k in first:
            np.testing.assert_array_equal(first[k], second[k])

    def test_right_scale_using_initial_observations_only(self):
        d = rate.fixed(lab())
        self.assertAlmostEqual(shift.scale(d), np.exp(d.w @ np.log(d.x[:, 1])))
        for local in [False, True]:
            ref = batch.forecasts(d, d, local=local)
            self.assertTrue(np.isfinite(ref["scaled"]).all())
            np.testing.assert_allclose(ref["scaled"], ref["unscaled"])
        np.testing.assert_allclose(
            shift.predict(None, d)["batch"], rate.predict(None, d)["mix"], atol=1e-12
        )

    def test_growth_units_do_not_change_calibrated_prediction(self):
        x = lab()
        a = rate.fixed(x)
        for _, r in x:
            r[:, 1] *= 3
        b = rate.fixed(x)
        for k in ["history", "scaled", "scaled_quad", "excluding"]:
            np.testing.assert_allclose(
                batch.forecasts(a, a)[k], batch.forecasts(a, b)[k], atol=1e-10
            )
        for use, key in [(True, "scaled"), (False, "history")]:
            f = m.EarlyTransition.fit(a, use)
            p = f.forecast(b.x[:, 0], b.x[:, 4], b.x[:, 6], b.x[:, 1], shift.scale(b))
            np.testing.assert_allclose(batch.forecasts(a, b)[key], p, atol=1e-11)
            if use:
                with self.assertRaises(ValueError):
                    f.forecast(2.0, 1.0, 0.0)
            with self.assertRaises(ValueError):
                f.forecast(2.0, 0.0, 0.0)

    def test_no_future_calendar_substitute(self):
        rows = [(0, series()), (0, series())]
        time = [np.arange(4) * 2, np.arange(4) * 2 + 100]
        f = calendar.fixed_alt(rows, time)
        self.assertTrue(np.isnan(f.extra[:2]).all())
        self.assertTrue(np.isfinite(f.extra[2:]).all())
        self.assertTrue(np.isnan(calendar.rolling_alt(rows, time, True)[:2]).all())

    def test_forecast_speed_time_and_mixed(self):
        for a in [0.0, 0.5, 1.0]:
            c = m.RateClock(a, -0.1)
            self.assertAlmostEqual(c.forecast(3.0, 4.0), -0.3 * 4**a)
        with self.assertRaises(ValueError):
            m.RateClock(1.1, 1.0).forecast(2, 1)

    def test_derivative_certificate_and_counterexample(self):
        def rows(speed, rate_of_loss):
            t = np.array([0.0, 1.0, 2.0])
            return rate.fixed(
                [
                    (i, np.column_stack([t, t * speed, -t * rate_of_loss, t]))
                    for i in range(3)
                ]
            )

        a = rows(1.0, 1.0)
        good = envelope.bound(a, rows(2.0, 0.5))
        self.assertTrue(good["increasing"])
        bad = envelope.bound(a, rows(2.0, 1.5), limit=6)
        self.assertFalse(bad["increasing"])
        self.assertGreater(bad["negative"], 0)
        self.assertGreater(bad["positive"], 0)
        self.assertGreater(bad["unresolved"], 0)
        with self.assertRaises(ValueError):
            envelope.bound(a, rows(0.0, 1.0))

    @unittest.skipUnless(
        find_spec("scipy") and find_spec("openpyxl"), "Requires figure dependencies"
    )
    def test_weight_polynomial(self):
        from studies.telomere.mitolink import mixture

        r = np.array([[0.1, 0.5], [-0.3, 0.4]])
        w = np.array([0.4, 0.6])
        q = mixture.poly(r, w)
        for u in np.linspace(0, 1, 11):
            self.assertAlmostEqual(
                np.polyval(q, u), w @ ((1 - u) * r[0] + u * r[1]) ** 2
            )
        self.assertAlmostEqual(mixture.minimum([1.0, -1.0, 0.0])["mse"], -0.25)
        self.assertEqual(mixture.minimum([-1.0, 0.2, 2.0])["sturm_weight"], 1.0)


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Frozen(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.early = root / "early.csv"
        self.later = root / "later.csv"
        self.data = "donor,series,gap,elapsed,first,second,doublings\na,first,8,20,1.2,1.1,2.1\nb,next,7,20,1.0,1.05,1.9\nc,last,8,20,1.4,1.2,2.3\n"
        self.early.write_text(self.data)
        self.out = "series,later\nlast,1.25\nfirst,1.11\nnext,1.06\n"

    def test_change_detected_before_opening_outcomes(self):
        digest = fresh.freeze(self.early)[0]
        self.early.write_text(self.data.replace("1.05", "1.06"))
        with self.assertRaisesRegex(ValueError, "commitment"):
            fresh.score(self.early, self.later, digest)

    def test_held_out_sensitivity_and_missing_series(self):
        digest = fresh.freeze(self.early)[0]
        self.later.write_text(self.out)
        a = fresh.score(self.early, self.later, digest)
        self.assertEqual(a["donors"], 3)
        self.assertEqual(a["series"], 3)
        self.later.write_text(self.out.replace("1.25", "0.65"))
        self.assertNotEqual(
            fresh.score(self.early, self.later, digest)["mse"], a["mse"]
        )
        for txt in (
            self.out.replace("last", "other"),
            self.out + "first,1.00\n",
            self.out.replace("1.25", "nan"),
            self.out.replace("1.25", "0"),
        ):
            self.later.write_text(txt)
            with self.assertRaises(ValueError):
                fresh.score(self.early, self.later, digest)

    def test_forbid_future_and_invalid_inputs(self):
        for txt in (
            self.data.replace("first,second", "first,later"),
            self.data.replace("8,20", "0,20"),
            self.data.replace("1.05", "NaN"),
            self.data.replace("c,last", "a,last"),
        ):
            self.early.write_text(txt)
            with self.assertRaises(ValueError):
                fresh.freeze(self.early)
