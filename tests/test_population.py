"""Independent checks of the information available to each population projection."""

import json
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

from biotwinbench import cli
from biotwinbench.simulators import (
    adult_validation,
    period_rates,
    period_tables,
    population,
    virtual_human,
)

# Newest period year published strictly before January 1 of each target year.
_LATEST = {
    2018: 2014,
    2019: 2015,
    2020: 2017,
    2021: 2018,
    2022: 2018,
    2023: 2020,
    2024: 2021,
    2025: 2021,
    2026: 2023,
    2027: 2024,
}
_AGES = range(20, 101)


class PopulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arms = virtual_human.simulate(seed=7)["arms"]
        cls.raw = [
            {age: arms[name]["years"][age]["adult"]["survival"] for age in _AGES}
            for name in ("original", "reciprocal")
        ]
        cls.shape = {a: (cls.raw[0][a] + cls.raw[1][a]) / 2 for a in _AGES}

    def assert_curves(self, report):
        for name, curve in report["curves"].items():
            with self.subTest(curve=name):
                self.assertEqual(set(curve), set(_AGES))
                self.assertEqual(curve[20], 1.0)
                self.assertTrue(
                    all(0 < curve[a + 1] <= curve[a] for a in range(20, 100))
                )

    def test_publication_boundary_and_no_gapped_windows(self):
        with patch.dict(period_tables.RELEASED, {2018: "2020-01-01"}):
            self.assertEqual(population.vintages(2020), list(range(2013, 2018)))
        with patch.dict(period_tables.RELEASED, {2018: "2019-12-31"}):
            self.assertEqual(population.vintages(2020), list(range(2014, 2019)))
        with (
            patch.dict(period_tables.RELEASED, {2016: "2020-01-02"}),
            self.assertRaisesRegex(ValueError, "consecutive"),
        ):
            population.vintages(2020)

    def test_forecast_reads_only_published_tables_and_no_rates(self):
        for year, latest in _LATEST.items():
            expected = list(range(latest - 4, latest + 1))
            with (
                self.subTest(year=year),
                patch.object(
                    period_tables, "survival", wraps=period_tables.survival
                ) as read,
                patch.object(
                    period_rates,
                    "rates",
                    side_effect=AssertionError("Forecast read rates"),
                ),
                patch.object(
                    virtual_human, "adjust_survival", side_effect=AssertionError
                ),
                patch.object(
                    adult_validation, "validation_report", side_effect=AssertionError
                ),
            ):
                report = population.project(year, pairs=1)
                self.assertEqual(
                    [call.args[0] for call in read.call_args_list], expected
                )
                self.assertEqual(report["table_years"], expected)
                self.assertEqual(report["rate_years"], [])
                self.assertEqual(report["mode"], "forecast")
                self.assertEqual(report["year"], year)
                self.assertEqual(report["first_seed"], 0)
                self.assertEqual(report["pairs"], 1)
                self.assert_curves(report)

    def test_panel_matches_unadjusted_linked_arms(self):
        with (
            patch.object(virtual_human, "adjust_survival", side_effect=AssertionError),
            patch.object(virtual_human, "_scales", side_effect=AssertionError),
            patch.object(
                adult_validation, "training_survival", side_effect=AssertionError
            ),
            patch.object(
                adult_validation, "training_child_survival", side_effect=AssertionError
            ),
        ):
            raw = population._panel(7, 1)
        self.assertEqual(raw, self.raw)
        self.assertNotEqual(raw[0], raw[1])
        self.assertEqual(population._mean_curve(raw), self.shape)

    def test_five_year_anchors_and_within_band_shapes(self):
        curves = population.project(2024, seed=7, pairs=1)["curves"]
        history = [period_tables.survival(y) for y in range(2017, 2022)]
        anchor = {a: sorted(c[a] for c in history)[2] for a in _AGES}
        self.assertEqual(curves["latest_table"], history[-1])
        self.assertEqual(curves["median_only"], anchor)
        shapes = {
            "linked_forecast": self.shape,
            "unlinked_shape": {
                r["age"]: r["survival"] for r in virtual_human._reference()
            },
            "flat_shape": None,
        }
        # Compute cumulative proportions directly from the band endpoints,
        # independently of the simulator's annual hazard bookkeeping.
        for name, shape in shapes.items():
            for lo in range(20, 100, 5):
                hi = lo + 5
                for age in range(lo, hi + 1):
                    if shape is None:
                        fraction = (age - lo) / 5
                    else:
                        fraction = math.log(shape[age] / shape[lo]) / math.log(
                            shape[hi] / shape[lo]
                        )
                    expected = anchor[lo] * (anchor[hi] / anchor[lo]) ** fraction
                    self.assertAlmostEqual(
                        curves[name][age], expected, places=12, msg=(name, age)
                    )
        # No simulated losses in a band must fall back to equal log hazards.
        flat = population._allocate(anchor, dict.fromkeys(_AGES, 1.0))
        for a, hazard in flat.items():
            self.assertAlmostEqual(
                math.exp(-hazard), curves["flat_shape"][a + 1] / curves["flat_shape"][a]
            )

    def test_trend_uses_elapsed_years_and_keeps_the_allocation_control(self):
        # These targets have the same five available periods. With log-linear
        # band hazards the projected values can be calculated without fitting.
        def known_curve(elapsed):
            curve = {20: 1.0}
            for a in range(20, 100):
                hazard = 0.01 * (1.02 if a < 60 else 0.99) ** elapsed
                curve[a + 1] = curve[a] * math.exp(-hazard)
            return curve

        history = {y: known_curve(y - 2016) for y in range(2014, 2019)}
        for year in (2021, 2022):
            with patch.object(
                period_tables, "survival", side_effect=history.__getitem__
            ):
                report = population.project(year, seed=7, pairs=1)
            self.assertFalse(report["trend_guard"]["fallback_to_median"])
            curves = report["curves"]
            full = known_curve(year - 2016)
            half = known_curve((year - 2016) / 2)
            self.assertEqual(curves["guarded_trend"], curves["unguarded_trend"])
            for a in _AGES:
                self.assertAlmostEqual(curves["guarded_trend"][a], full[a], places=12)
                self.assertAlmostEqual(
                    curves["guarded_half_trend"][a], half[a], places=12
                )
                lo = min(a - a % 5, 95)
                hi = lo + 5
                fraction = math.log(self.shape[a] / self.shape[lo]) / math.log(
                    self.shape[hi] / self.shape[lo]
                )
                expected = full[lo] * (full[hi] / full[lo]) ** fraction
                self.assertAlmostEqual(curves["guarded_linked"][a], expected, places=12)

    def test_repeated_median_resists_one_outlying_period(self):
        years = list(range(2013, 2018))
        history = [period_tables.survival(2014) for _ in years]
        history[1] = period_tables.survival(2017)
        full, half = population._trend_curves(2020, years, history)
        for a in range(20, 101, 5):
            self.assertAlmostEqual(full[a], history[0][a], places=12)
            self.assertAlmostEqual(half[a], history[0][a], places=12)

    def test_guard_requires_strict_majority_and_preserves_both_shapes(self):
        def guard(*levels):
            history = [dict.fromkeys(_AGES, v) for v in levels]
            return population._trend_guard(history)

        self.assertEqual(guard(1, 1, 1, 1, 1)["largest_change_share"], 0)
        self.assertFalse(guard(1, 1, 0.5, 0.75, 1)["fallback_to_median"])
        self.assertTrue(guard(1, 1, 0.5, 0.75, 0.75)["fallback_to_median"])
        for year in (2023, 2024):
            report = population.project(year, pairs=1)
            self.assertTrue(report["trend_guard"]["fallback_to_median"])
            curves = report["curves"]
            self.assertEqual(curves["guarded_trend"], curves["flat_shape"])
            self.assertEqual(curves["guarded_half_trend"], curves["flat_shape"])
            self.assertEqual(curves["guarded_linked"], curves["linked_forecast"])
            self.assertNotEqual(curves["unguarded_trend"], curves["guarded_trend"])

    def test_reconstruction_age_groups_and_input_sources(self):
        base = period_tables.survival(2019)
        start = period_rates.rates(2019)
        for year in (2020, 2024):
            end = period_rates.rates(year)
            with (
                patch.object(
                    period_tables, "survival", wraps=period_tables.survival
                ) as tables,
                patch.object(period_rates, "rates", wraps=period_rates.rates) as rates,
            ):
                report = population.project(
                    year, seed=7, pairs=1, use_period_rates=True
                )
            self.assertEqual([call.args[0] for call in tables.call_args_list], [2019])
            self.assertEqual(
                [call.args[0] for call in rates.call_args_list], [2019, year]
            )
            self.assertEqual(report["mode"], "reconstruction")
            self.assertEqual(report["table_years"], [2019])
            self.assertEqual(report["rate_years"], [2019, year])
            self.assert_curves(report)
            curves = report["curves"]
            self.assertEqual(curves["fixed_2019"], base)
            rates_only = curves["rates_only"]
            linked = curves["linked_reconstruction"]
            # The transition out of age 24 still belongs to 15–24. The last
            # group stays open through the transition from age 99 to 100.
            for group in range(15, 86, 10):
                multiplier = end[group] / start[group]
                for a in range(max(20, group), 100 if group == 85 else group + 10):
                    self.assertAlmostEqual(
                        rates_only[a + 1] / rates_only[a],
                        (base[a + 1] / base[a]) ** multiplier,
                        places=12,
                    )
                    lo = a - a % 5
                    hi = lo + 5
                    fraction = math.log(self.shape[a + 1] / self.shape[lo]) / math.log(
                        self.shape[hi] / self.shape[lo]
                    )
                    self.assertAlmostEqual(
                        linked[a + 1] / linked[lo],
                        (base[hi] / base[lo]) ** (multiplier * fraction),
                        places=12,
                    )

    def test_metrics_exclude_age_20_and_use_percentage_points(self):
        truth = dict.fromkeys(_AGES, 0.5)
        prediction = {**truth, 20: 1, 21: 0.75, 100: 0.375}
        score = population._metrics(prediction, truth)
        self.assertAlmostEqual(score["mae_pp"], 37.5 / 80)
        self.assertAlmostEqual(score["bias_pp"], 12.5 / 80)
        self.assertAlmostEqual(score["rmse_pp"], math.sqrt((25**2 + 12.5**2) / 80))
        self.assertEqual(score["max_error_pp"], 25)

    def test_invalid_settings_are_rejected(self):
        for year in (2017, 2028, 2024.0, "2024", True, None):
            with self.subTest(year=year), self.assertRaises(ValueError):
                population.project(year, pairs=1)
        for year in (2019, 2025, 2024.0, "2024"):
            with self.subTest(reconstruction=year), self.assertRaises(ValueError):
                population.project(year, pairs=1, use_period_rates=True)
        for key, invalid in (
            ("seed", (-1, True, 1.0)),
            ("pairs", (0, 257, True, 1.0)),
            ("use_period_rates", (0, 1, None)),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    population.project(2023, **{"pairs": 1, key: value})

    def test_cli_matches_api_in_both_modes(self):
        for use_rates in (False, True):
            args = ["population", "--year", "2023", "--pairs", "1"]
            if use_rates:
                args.extend(["--seed", "7", "--use-period-rates"])
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main(args), 0)
            expected = population.project(
                2023, seed=7 if use_rates else 0, pairs=1, use_period_rates=use_rates
            )
            self.assertEqual(
                json.loads(out.getvalue()),
                json.loads(json.dumps(expected, allow_nan=False)),
            )
        for args in ([], ["--year", "2026", "--use-period-rates"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(["population", "--pairs", "1", *args])
            self.assertEqual(error.exception.code, 2)
