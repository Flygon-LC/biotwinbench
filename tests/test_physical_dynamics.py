"""Synthetic next-visit calibration and forecast checks. No source data required."""

import math
import unittest
from pathlib import Path
from unittest.mock import patch

from biotwinbench.simulators import physical_dynamics as sim
from scripts import build_visit

A = (30, 60, 20)
B = (24, 48, 20)
C = (12, 48, 20)
TRAIN = [(60, sex, A, B, C) for sex in (1, 2)]


class PhysicalDynamicsTest(unittest.TestCase):
    def assertVisit(self, actual, expected):
        for value, truth in zip(actual, expected, strict=True):
            self.assertAlmostEqual(value, truth)

    def test_input_bounds_and_valid_rollout_ages(self):
        model = sim.calibrate(TRAIN, physiology=False)
        for age in (19, 107.1, True, math.nan, math.inf):
            with self.subTest(age=age), self.assertRaises(ValueError):
                sim.forecast(model, age, 1, A, B)
        for sex in (0, 3, True, "1", None):
            with self.subTest(sex=sex), self.assertRaises(ValueError):
                sim.forecast(model, 60, sex, A, B)
        for steps in (0, -1, 21, True, 1.0):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                sim.forecast(model, 60, 1, A, B, steps)
        self.assertVisit(sim.forecast(model, 107, 2, A, B)[0], C)
        with self.assertRaises(ValueError):
            sim.forecast(model, 107, 2, A, B, 2)
        for bad in (
            (1, 2),
            *((1, x, 1) for x in (0, -1, 1001, True, math.nan, math.inf)),
        ):
            for j in range(3):
                record = [60, 1, A, B, C]
                record[j + 2] = bad
                with self.subTest(j=j, bad=bad), self.assertRaises(ValueError):
                    sim.calibrate([tuple(record), TRAIN[1]], physiology=False)

    def test_standardized_ridge_free_intercept_and_constant_column(self):
        # z = +/-1, slope 2 before the unit penalty, 1 after shrinkage.
        fit = sim.regression([(1, 7), (9, 7)], [1, 5], [1, 1])
        self.assertEqual(fit["coef"], [1, 0])
        self.assertAlmostEqual(sim.apply(fit, (5, 7)), 3)
        self.assertAlmostEqual(sim.apply(fit, (9, 11)), 4)
        with self.assertRaises(ValueError):
            sim.regression([(1,)], [2], [1])
        with self.assertRaises(ValueError):
            sim.regression([(1,), (2,)], [2, 3], [1, 1])

    def test_observation_mapping_and_recursive_change(self):
        # A 50% grip loss per kg combined with 25% lean growth gives 0.625x grip.
        target = (15, 60, 22)
        model = sim.calibrate([(60, s, A, B, target) for s in (1, 2)], physiology=False)
        self.assertVisit(
            [rule["intercept"] for rule in model["rules"]],
            [math.log(0.5), math.log(1.25), math.log(1.1)],
        )
        one, two = sim.forecast(model, 60, 1, A, B, 2)
        self.assertVisit(one, target)
        self.assertVisit(two, (9.375, 75, 24.2))
        self.assertEqual([two], sim.forecast(model, 64, 1, B, one))

    def test_fitted_history_effect_feeds_its_prediction_back(self):
        # Only the prior change in log fat varies. Its standardized slope
        # shrinks by 1 / 1.1, and the second step gets the predicted change.
        low, high = (30, 60, 10), (30, 60, 40)
        model = sim.calibrate(
            [(60, 1, low, A, high), (60, 1, high, A, low)], physiology=False
        )
        factor = 1 / 1.1
        one, two = sim.forecast(model, 60, 1, low, A, 2)
        self.assertVisit(one, (30, 60, 20 * 2**factor))
        self.assertVisit(two, (30, 60, 20 * 2 ** (factor + factor**2)))
        self.assertVisit(
            sim.forecast(model, 60, 1, high, A)[0], (30, 60, 20 / 2**factor)
        )

    def test_drift_uses_grip_per_lean_and_refits_without_the_path(self):
        # The first change is entirely lean, the next entirely strength per kg.
        trajectory = [
            {
                "age": age,
                "organs": {
                    "musculoskeletal": {"grip_strength_kg": g, "lean_mass_kg": m},
                    "metabolic_hepatic": {"visceral_adiposity": age},
                },
            }
            for age, g, m in (
                (60, 30, 60),
                (61, 30, 15),
                (64, 24, 48),
                (68, 12, 48),
                (72, 12, 24),
            )
        ]
        sim._path.cache_clear()
        self.addCleanup(sim._path.cache_clear)
        with patch.object(
            sim.aging, "simulate", return_value={"trajectory": trajectory}
        ) as run:
            # Geometric interpolation of lean mass, no synthetic drift for DXA fat.
            self.assertVisit(sim._at(60.5), (0, math.log(30), 0))
            model = sim.calibrate(TRAIN)
            for rule in model["rules"]:
                self.assertVisit(rule["mean"][-3:], (0, 0, 0))
                self.assertAlmostEqual(rule["intercept"], 0)
            one, two = sim.forecast(model, 60, 1, A, B, 2)
            self.assertVisit(one, C)
            self.assertVisit(two, (12, 24, 20))
            run.assert_called_once_with(
                feedback="combined",
                seed=42,
                arm="original",
                steps_per_year=12,
                end_age=115,
            )
        with patch.object(sim, "_path", side_effect=AssertionError):
            neutral = sim.calibrate(TRAIN, physiology=False)
            self.assertAlmostEqual(neutral["rules"][0]["intercept"], math.log(0.5))
            self.assertVisit(sim.forecast(neutral, 64, 1, B, C)[0], (6, 48, 20))


class BuildVisitTest(unittest.TestCase):
    def test_fold_separation_and_next_visit_excluded_from_predictions(self):
        # Five interleaved folds. Each person's change also identifies the fold.
        dev = [(50 + i / 10, 1 + i % 2, A, B, (24 + i % 5, 49, 21)) for i in range(160)]
        groups = {
            "development": dev,
            "additional": [(70, 1, A, B, C)],
            "repeat": [(70, 1, A, B, (14, 51, 24))],
        }
        with (
            patch.object(build_visit.extension_people, "panels", return_value=groups),
            patch.object(
                build_visit.personal_simulator, "predict", return_value=(A, B)
            ),
            patch.object(sim, "_at", return_value=(0, 0, 0)),
            patch.object(build_visit, "train", wraps=build_visit.train) as train,
        ):
            packet, moments, model, errors = build_visit.build(Path("synthetic"))
        self.assertTrue(model["physiology"])
        self.assertEqual(train.call_count, 6)
        self.assertEqual(len(packet["folds"]), 5)
        for k, fold in enumerate(packet["folds"]):
            expected = [row for i, row in enumerate(dev) if i % 5 != k]
            self.assertEqual(train.call_args_list[k].args, (expected,))
            self.assertEqual(fold["grip"]["mean"][0], -k)
        self.assertEqual(train.call_args.args, (dev,))
        self.assertEqual(packet["development"]["grip"]["second"][0][0], 6)
        self.assertEqual(moments["additional"]["grip"]["mean"][0], 12)
        # Identical histories with different targets must yield identical forecasts
        # across all eight methods. Only the signed errors change.
        for j, delta in enumerate((2, 3, 4)):
            for a, b in zip(
                errors["additional"][0][j], errors["repeat"][0][j], strict=True
            ):
                self.assertAlmostEqual(a - b, delta)
