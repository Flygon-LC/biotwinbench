"""Synthetic tests of two-reading forecasts, donor-level scoring and error bounds."""

import unittest
from fractions import Fraction
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np

    from biotwinbench.simulators import telomere_mitotic as m


def series(i):
    days = np.array([0.0, 2.0, 4.0, 7.0])
    divisions = 10 + i + days * (2 + i) / 4
    divisions[2:] += 0.05 * (i + 1)
    return np.column_stack([days, divisions, 4 - divisions / 8])


def cohort():
    return [(i, series(i)) for i in range(5)] + [(0, series(0.5))]


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class TestMitotic(unittest.TestCase):
    def test_projection_clips_velocity_and_preserves_minimum_reserve(self):
        h, v, x, cap = m.project((1, 50), (3, 61), [4, 8, 1000])
        np.testing.assert_array_equal(h, [1, 5, 997])
        self.assertEqual(v, 2)
        np.testing.assert_array_equal(x, [2, 10, 1994])
        np.testing.assert_allclose(cap, 5 * (1 - np.exp(-x / 5)))
        self.assertEqual(cap[-1], 5)
        _, v, x, cap = m.project((1, 5), (3, 4), [6, 9])
        self.assertEqual(v, 0)
        np.testing.assert_array_equal(x, [0, 0])
        np.testing.assert_array_equal(cap, [0, 0])

    def test_invalid_prefix_target_and_folds(self):
        for dates in ([1], [2], [3, np.inf]):
            with self.subTest(dates=dates), self.assertRaises(ValueError):
                m.project((1, 1), (2, 2), dates)
        path = series(0)
        for bad in (path[:2], path[[0, 1, 1]], path[:, :0], path[:, :2], path * np.nan):
            with self.assertRaises(ValueError):
                m.History.make([(0, bad)])
        train = m.History.make(cohort()[:2])
        with self.assertRaises(ValueError):
            m.tuned(train, train, 0)
        with self.assertRaises(ValueError):
            m.slope(np.zeros(2), np.ones(2), np.ones(2))

    def test_weight_per_donor_subculture_and_visit(self):
        path = np.column_stack([np.arange(5)] * 2)
        data = m.History.make([("A", path[:3]), ("B", path[:4]), ("A", path)], None)
        self.assertEqual((data.n, data.nseries), (2, 3))
        np.testing.assert_allclose(data.weights, [1 / 4] * 3 + [1 / 12] * 3)
        errors = np.array([2, 8, 18, 10, 13, 16])
        np.testing.assert_allclose(data.losses(errors), [7.5, 13])
        np.testing.assert_allclose(data.losses(errors, first_only=True), [6, 8])
        train, held = next(data.split())
        self.assertEqual((train.nseries, held.nseries), (1, 2))
        np.testing.assert_allclose(held.weights, [1 / 2] + [1 / 6] * 3)

    def test_ridge_keeps_training_scale_and_unpenalized_intercept(self):
        def path(h, y):
            return [[0, 0], [1, 1], [1 + h, 1 + y]]

        train = m.History.make([(0, path(1, 3)), (1, path(3, 7))], None)
        test = m.History.make([(2, path(4, 0)), (3, path(1000, 0))], None)
        # h and x are identical, with mean 2 and SD 1. Only their sum matters.
        expected = [5 + 4 * 2 / (2 + p) for p in m.PENALTIES]
        for quad in (False, True):
            pred = m.ridge_grid(train, test, 0, quad)
            np.testing.assert_allclose(pred[0], expected, rtol=1e-12)

    def test_future_readings_do_not_enter_predictions_or_tuning(self):
        rows = cohort()
        data = m.History.make(rows)
        for donor, path in rows:
            if donor == 0:
                path[2:, 1:] += [1000, -500]
        changed = m.History.make(rows)
        held = data.groups == 0
        self.assertTrue(np.all(changed.actual[held] != data.actual[held]))
        train = data.subset(~held)
        for j in (0, 1):
            p, params = m.forecast(train, data.subset(held), j)
            q, new_params = m.forecast(train, changed.subset(held), j)
            self.assertEqual(params, new_params)
            for name in p:
                np.testing.assert_array_equal(p[name], q[name])
            for fit in (m.local, lambda d, k: m.adjusted(d, k, -0.125)):
                np.testing.assert_array_equal(fit(data, j)[held], fit(changed, j)[held])
        for a, b in zip(m.refit_growth(data), m.refit_growth(changed), strict=True):
            np.testing.assert_array_equal(a[held], b[held])

    def test_link_uses_actual_source_growth_and_clips_positive_rates(self):
        train = m.History.make(cohort())
        test = m.History.make([(5, series(5))])
        p, params = m.forecast(train, test, 1)
        self.assertAlmostEqual(params["molecular_rate"], -1 / 8)
        np.testing.assert_allclose(p["saturating"], -test.saturation / 8)
        train.actual[:, 1] *= -1
        p, params = m.forecast(train, test, 1)
        self.assertEqual(params["molecular_rate"], 0)
        np.testing.assert_array_equal(p["saturating"], [0, 0])


@unittest.skipUnless(
    find_spec("numpy") and find_spec("openpyxl"), "Needs study dependencies"
)
class TestMitoticStudy(unittest.TestCase):
    def test_losing_to_linear_fails_even_when_zero_is_beaten(self):
        from studies.telomere.mitotic import evaluate

        train = m.History.make(cohort())
        test = m.History.make([(i, series(i)) for i in range(5, 9)])
        report = evaluate.external(train, test, 1)
        self.assertAlmostEqual(report["scores"]["observed"]["mse"], 0)
        self.assertTrue(report["checks"]["zero"]["passes"])
        self.assertLess(report["checks"]["linear"]["interval"][1], 0)
        self.assertFalse(report["checks"]["linear"]["passes"])
        self.assertFalse(report["passes"])

    def test_sisters_require_same_donor_prefix_dates_and_forecast_day(self):
        from studies.telomere.mitotic import match

        rows = cohort()
        rows[-1][1][-1, 0] += 1
        other = series(2)
        other[0, 0] += 1
        rows.append((0, other))
        data = m.History.make(rows)
        train = m.History.make([(i, series(i)) for i in range(5, 9)])
        scores = match.sisters(train, data, rows)
        for key in ("change", "level"):
            result = scores[key]
            self.assertEqual((result["n"], result["days"], result["pairs"]), (1, 1, 1))
            self.assertAlmostEqual(result["results"]["observed"]["mse"], 0)
        self.assertAlmostEqual(
            scores["level"]["results"]["repeat"]["mse"],
            scores["change"]["results"]["zero"]["mse"],
        )

    @unittest.skipUnless(find_spec("scipy"), "Needs SciPy")
    def test_monotone_certificate_ties_and_incomparable_points(self):
        from studies.telomere.mitotic import bound

        coords = np.array([[0, 1], [1, 1], [1, 1], [2, 0]])
        y = np.array([4.0, 0.0, 1.0, -8.0])
        w = [Fraction(1, n) for n in (4, 8, 8, 2)]
        # Pool the first three at 9/4. The last point is unconstrained.
        optimum = Fraction(51, 32)
        fit = bound.optimal(coords, y, w)
        self.assertEqual(fit["comparisons"], 4)
        self.assertLessEqual(fit["lower"], optimum)
        self.assertGreaterEqual(fit["upper"], optimum)
        self.assertLess(fit["upper"] - fit["lower"], 1e-12)
        order = (coords[:, None] <= coords[None, :]).all(axis=2)
        for i, j, u in [(0, 3, 1), (0, 1, -1)]:
            with self.assertRaises(ValueError):
                bound.certify(order, y, w, [i], [j], [u])

    @unittest.skipUnless(find_spec("scipy"), "Needs SciPy")
    def test_retained_fraction_bound_and_zero_speed(self):
        from studies.telomere.mitotic import shape

        cases = [(0, 2), (1, 0), (2, 3), (1, 0)]
        rows = [(i, [[0, 2 - v], [1, 2], [2, 2 + y]]) for i, (v, y) in enumerate(cases)]
        result = shape.envelope(m.History.make(rows, None))
        # Zero speed costs 2²/4. The other three pool at retained fraction 1.
        self.assertEqual(result["zero_speed"], 1)
        self.assertAlmostEqual(result["slower"], 5 / 4)
        for key in ("retained", "joint"):
            self.assertLessEqual(result[key], Fraction(7, 4))
            self.assertAlmostEqual(result[key], 7 / 4)


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "openpyxl", "scipy")), "Requires study packages"
)
class TestModelComparisons(unittest.TestCase):
    def test_timing_does_not_reveal_future_measurements(self):
        from studies.telomere.mitotic import clocks, passage, relay

        rows = [(i, series(i)) for i in range(5)]
        modified = [(i, t.copy()) for i, t in rows]
        modified[0][1][2:, 1:] += [80, 0.5]
        for mode in ("linear", "saturating"):

            def predict(x, mode=mode):
                return clocks.predictions(clocks.data(x, mode, False))

            a, b = map(predict, [rows, modified])
            for k in a:
                np.testing.assert_array_equal(a[k][:2], b[k][:2])
        for make in (m.History.make, passage.passages):
            a, b = map(make, [rows, modified])
            np.testing.assert_array_equal(a.design, b.design)
        original = relay.folds(m.History.make(rows))
        changed = relay.folds(m.History.make(modified))
        for k in original:
            np.testing.assert_array_equal(original[k][:2], changed[k][:2])

    def test_slope_constraints_and_duplicate_predictors(self):
        from studies.telomere.mitotic.limit import floor

        x = list(map(Fraction, [0, 1, 2]))
        w = [Fraction(1, 3)] * 3
        y = [v + 5 for v in x]
        self.assertEqual(floor(y, [x, x], w, True), 0)
        self.assertEqual(floor(y, [x], w, False), Fraction(110, 3))
        self.assertEqual(floor(y, [[Fraction(0)] * 3], w, True), Fraction(2, 3))
        self.assertEqual(floor([-v for v in x], [x], w, False), 0)

    def test_conservative_digitization_ranges(self):
        from studies.telomere.mitotic import passage

        a = [(i, series(i)) for i in range(4)]
        b = [(i, series(i)) for i in range(5, 9)]
        for rows in (a, b):
            for _, t in rows:
                t[:, 2] += 5
        for j in (0, 1):
            low, high = passage.uncertainty(
                passage.changes(a, pixels=4), passage.changes(b, pixels=4), j
            )
            for sign in [-1, 1]:

                def perturb(rows, direction):
                    return [
                        (
                            i,
                            t
                            + np.array([1, -1, 1, -1])[:, None]
                            * np.array([0, 0.26, 0.038])
                            * direction,
                        )
                        for i, t in rows
                    ]

                x = passage.changes(perturb(a, sign))
                y = passage.changes(perturb(b, -sign))
                name = ("passage", "count")[j]
                val = passage.conditional(x, y)["mse"][name]
                self.assertLessEqual(low, val)
                self.assertGreaterEqual(high, val)

    def test_passage_comparison_averages_replicates_and_refits(self):
        from studies.telomere.mitotic import clocks

        rows = cohort()
        for i, t in rows:
            t[:, 2] = np.exp(-t[:, 0] * 0.1)
        d = clocks.data(rows, "observed", False)
        self.assertAlmostEqual(d.weights[d.groups == 0].sum(), 0.2)
        p = clocks.predictions(d)
        np.testing.assert_allclose(p["passage"], d.actual[:, 1])
        np.testing.assert_allclose(p["both"], d.actual[:, 1])
        with self.assertRaises(ValueError):
            m.passage_prediction(d, d, (2,))

    def test_aggregate_integrity_and_omission_gate(self):
        from studies.telomere.mitotic import replay

        out = replay.check()
        self.assertFalse(out["clocks"]["saturating"]["local"]["oja"]["both"]["passes"])
        self.assertGreater(
            out["clocks"]["saturating"]["local"]["oja"]["both"]["interval"][0], 0
        )
        self.assertLess(
            out["clocks"]["saturating"]["local"]["oja"]["both"]["min_omit"], 0
        )


if __name__ == "__main__":
    unittest.main()
