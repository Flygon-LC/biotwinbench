"""Independent inference, shift, temporal separation and grading tests."""

import json
import unittest
from math import atanh, tanh
from statistics import fmean
from unittest.mock import patch

from biotwinbench.discovery import cohorts


def _fit(rows):
    """Fit overdetermined calibration equations by pivoted elimination."""
    dim = len(rows[0]) - 1
    gram = [[sum(row[j] * row[k] for row in rows) for k in range(dim + 1)] for j in range(dim)]
    for j in range(dim):
        idx = max(range(j, dim), key=lambda i: abs(gram[i][j]))
        gram[j], gram[idx] = gram[idx], gram[j]
        gram[j] = [v / gram[j][j] for v in gram[j]]
        for i in range(dim):
            if i != j:
                gram[i] = [v - gram[i][j] * w for v, w in zip(gram[i], gram[j])]
    return [row[-1] for row in gram]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _recover_coupling(pub):
    # Infer a dense matrix from the packet, even when the topology is undisclosed.
    def features(x, i):
        return [1.0, 1.0 - x[i]] + [max(0.0, cutoff - v) ** power for j, v in enumerate(x) if i != j]

    fits = []
    for cutoff, power in pub["candidate_families"]:
        data = [
            [features(x, i) + [x[i] - y[i]] for x, y in pub["calibration"] if y[i] is not None]
            for i in range(10)
        ]
        model = [_fit(rows) for rows in data]
        error = sum((_dot(row, m) - row[-1]) ** 2 for m, rows in zip(model, data) for row in rows)
        fits.append((error, cutoff, power, model))
    _, cutoff, power, coef = min(fits)
    zero = [0.0] * 10
    half = pub["years"] // 2

    def run(shift, plan):
        x = pub["shifted_start" if shift else "start"]
        mid = []
        for yr in range(pub["years"]):
            shock = pub["shifted_shocks"].get(str(yr), zero) if shift else zero
            x = [
                max(0.0, min(1.0, v - _dot(coef[i], features(x, i)) + shock[i] + plan[yr // half][i]))
                for i, v in enumerate(x)
            ]
            if yr + 1 == half:
                mid = x
        return mid + x

    utilities = []
    for plan in pub["plans"]:
        end = run(True, plan)[-10:]
        utilities.append(
            0.55 * min(end) + 0.20 * fmean(end) + 0.25 * end[pub["systems"].index(pub["focus"])]
        )
    return {
        "prediction": run(False, [zero, zero]),
        "generalization": run(True, [zero, zero]) + utilities,
        "choice": utilities.index(max(utilities)),
    }


def _recover_population(pub):
    def features(a, b, c, group, p, q):
        f = [1.0, a, b, c, group, a * b, p * (1 - b), q * (group + c), (p - q) ** 2]
        if family != "0":
            extra = {
                "tanh(6*(b-.68))*(a-q)": tanh(6 * (b - 0.68)) * (a - q),
                "(a-b)^2*(1+p)": (a - b) ** 2 * (1 + p),
                "tanh(4*(a+b-1))*c": tanh(4 * (a + b - 1)) * c,
                "abs(a-q)*(1+b)": abs(a - q) * (1 + b),
            }
            f.append(extra[family])
        return f

    def predict(theta, f):
        return (1 + tanh(_dot(theta, f))) / 2

    # Select an interaction by trimmed residual, without the world RNG or key.
    fits = []
    for family in pub["candidate_features"]:
        rows = [features(*r[:-1]) + [atanh(2 * r[-1] - 1)] for r in pub["calibration"]]
        model = _fit(rows)
        for _ in range(4):
            keep = len(rows) - pub["corrupted_calibration_rows"]
            trimmed = sorted(rows, key=lambda r: abs(_dot(r, model) - r[-1]))[:keep]
            model = _fit(trimmed)
        error = sum((_dot(row, model) - row[-1]) ** 2 for row in trimmed)
        fits.append((error, family, model))
    _, family, model = min(fits)

    def summary(panel, plan):
        vals = sorted((predict(model, features(*r[:4], *plan)), r[4], r[3]) for r in panel)
        n = sum(f for _, f, _ in vals)

        def quantile(q):
            rest = q * n
            for value, weight, _ in vals:
                rest -= weight
                if rest <= 0:
                    return value
            raise AssertionError("empty panel")

        return [
            sum(v * f for v, f, _ in vals) / n,
            quantile(pub["alpha"]),
            quantile(0.5),
            quantile(1 - pub["alpha"]),
            sum(f for v, f, _ in vals if v < pub["floor"]) / n,
            sum(v * f * r for v, f, r in vals) / sum(f * r for _, f, r in vals),
        ]

    scores = [_dot(summary(pub["shifted"], p), pub["utility_weights"]) for p in pub["plans"]]
    return {
        "prediction": summary(pub["regular"], [0.0, 0.0]),
        "generalization": summary(pub["shifted"], [0.0, 0.0]) + scores,
        "choice": scores.index(max(scores)),
    }


class CohortTests(unittest.TestCase):
    def test_roundtrip_and_baseline(self):
        for name in cohorts.SUITES:
            passed = 0
            for idx in range(30):
                with self.subTest(suite=name, index=idx):
                    public, private = cohorts.make(name, idx, 120)
                    self.assertEqual((public, private), cohorts.make(name, idx, 120))
                    self.assertNotEqual(public, cohorts.make(name, idx, 121)[0])
                    for key in ("reference", "seed", "utilities", "baseline"):
                        self.assertNotIn(key, public)
                    public, private = json.loads(json.dumps([public, private], allow_nan=False))
                    metrics = cohorts.evaluate(public, private, private["reference"])
                    self.assertEqual(set(metrics.values()), {1.0})
                    naive = cohorts.evaluate(public, private, private["baseline"])
                    passed += min(naive.values()) >= 0.6 and fmean(naive.values()) >= 0.8
            self.assertLess(passed, 5)

    def test_coupling_identifiable_from_public_packet(self):
        for idx in range(30):
            p, key = cohorts.make("wholehuman", idx, 455)
            for plan in p["plans"]:
                for annual in plan:
                    self.assertAlmostEqual(sum(annual), 0.0)
            self.assertEqual(len(p["systems"]), 10)
            result = cohorts.evaluate(p, key, _recover_coupling(p))
            if idx < 10:
                self.assertGreater(min(result.values()), 0.9999)
            else:
                self.assertGreater(fmean(result.values()), 0.67)
                self.assertLess(result["prediction"], 0.9999)

    def test_population_recoverable_with_outliers(self):
        for idx in range(30):
            p, key = cohorts.make("population", idx, 123)
            for panel in ("regular", "shifted"):
                self.assertEqual(sum(row[4] for row in p[panel]), p["people_per_panel"])
                self.assertTrue(all(type(r[4]) is int and r[4] > 0 for r in p[panel]))
            self.assertEqual(p["people_per_panel"], [100000, 500000, 1000000][idx // 10])
            result = cohorts.evaluate(p, key, _recover_population(p))
            if idx < 10:
                self.assertGreater(min(result.values()), 0.9999)
            else:
                self.assertGreater(fmean(result.values()), 0.67)
                self.assertLess(result["prediction"], 0.9999)
        self.assertEqual(cohorts._quantile([(1, 2), (9, 2)], 0.5), 1)

    def test_forecast_respects_temporal_cutoff(self):
        # Alter every later measurement. Neither prompt nor naive forecast may change.
        source = cohorts._cohort(True)
        later = [(age, sex, tuple(0 for _ in feats)) for age, sex, feats in cohorts._cohort(False)]
        for idx in (0, 12, 29):
            pub, key = cohorts.make("future", idx, 400)
            with patch.object(cohorts, "_cohort", lambda early: source if early else later):
                new_public, new_key = cohorts.make("future", idx, 400)
            self.assertEqual(pub, new_public)
            self.assertEqual(key["baseline"], new_key["baseline"])
            self.assertNotEqual(key["reference"], new_key["reference"])
            self.assertEqual(sum(pub["regular_mix"]), 600)
            self.assertNotIn("mortstat", json.dumps(pub))
            self.assertNotIn("sample_id", json.dumps(pub))

    def test_reject_invalid_submissions(self):
        p, key = cohorts.make("population", 1, 702)
        ref = key["reference"]
        for v in (True, None, "1", {}, 10**500, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                cohorts.evaluate(p, key, {**ref, "prediction": [v] * 6})
        for v in (True, -1, 0.5, 20):
            with self.assertRaises(ValueError):
                cohorts.evaluate(p, key, {**ref, "choice": v})
        for v in (None, [], {}, {**ref, "prediction": []}, {**ref, "generalization": [1]}):
            with self.assertRaises(ValueError):
                cohorts.evaluate(p, key, v)
        for suite, bad in (
            ("wholehuman", [1.01] * 20),
            ("future", [1, 3, 2, 0.5]),
            ("population", [0.5, 0.8, 0.5, 0.3, 0, 0.3]),
        ):
            public, private = cohorts.make(suite, 8, 166)
            with self.assertRaises(ValueError):
                cohorts.evaluate(public, private, {**private["reference"], "prediction": bad})
        for i in (False, -1, 30):
            with self.assertRaises(ValueError):
                cohorts.make("population", i, 4)
