"""Independent finite-mixture controls operate solely on the public packets."""

import json
import unittest
from math import exp, prod, tanh
from statistics import fmean

from biotwinbench.discovery import cohorts_stress as stress


def _average(rows, weights):
    return [sum(w * x for w, x in zip(weights, col)) / sum(weights) for col in zip(*rows)]


def _whole(p):
    def trajectory(model, initial, shocks, policy):
        graph, delay, threshold, gain, carry = model
        history = [initial]
        memory = [0.0] * 10
        for t in range(p["years"]):
            previous = history[-1]
            lag = history[max(t - delay, 0)]
            stage = policy[t // (p["years"] // 3)]
            row = []
            for i, j in enumerate(p["graphs"][graph]):
                m = carry * memory[i] + (1 - carry) * max(threshold - lag[j], 0.0)
                memory[i] = m
                v = 1.008 * previous[i] - 0.014 - gain * m**2 / (m**2 + 0.04)
                v += stage[i] * (1 - m) + shocks.get(str(t), [0.0] * 10)[i]
                row.append(max(0.0, min(v, 1.0)))
            history.append(row)
        return history

    zero = [[0.0] * 10] * 3
    rows, weights = [], []
    for model, prior in zip(p["models"], p["prior"]):
        weight = prior
        for site in p["sites"]:
            h = trajectory(model, site["initial"], site["shocks"], zero)
            weight *= sum(
                prod(
                    exp(-((h[t + dt][i] + b - y) ** 2) / (2 * p["sd"] ** 2)) for t, i, y in site["records"]
                )
                for dt in p["possible_clock_offsets"]
                for b in (-p["offset"], p["offset"])
            )
        weights.append(weight)
        values = []
        for start, events in [(p["regular"], {}), (p["shifted"], p["shocks"])]:
            h = trajectory(model, start, events, zero)
            values += h[p["years"] // 2] + h[-1]
        for policy in p["plans"]:
            end = trajectory(model, p["shifted"], p["shocks"], policy)[-1]
            values.append(0.35 * (end[p["focus"]] + min(end)) + 0.3 * fmean(end))
        rows.append(values)
    forecast = _average(rows, weights)
    choices = forecast[40:]
    return dict(prediction=forecast[:20], generalization=forecast[20:], choice=choices.index(max(choices)))


def _population(p):
    def subgroups(model, row, plan):
        a, b, rare = row[:3]
        k, h, r, l = model
        u, v = plan
        frac = 0.5 + 0.5 * tanh(2 * b + rare - 2 * h - 2 * r)
        for z, w in enumerate([1 - frac, frac]):
            x = 0.9 * a - 0.75 * b - 0.35 * rare + r * tanh(k * (a - b + u - h)) + z * (l * v - 0.6 * b)
            yield 0.5 + 0.5 * tanh(x - 0.65 * (v - u) ** 2), w

    weights = []
    for model, prior in zip(p["models"], p["prior"]):
        prob = prior
        for i in (0, 1):
            terms = []
            for f in p["flip_rates"]:
                term = 1
                for row in p["calibration"][i::2]:
                    n, k = row[-2:]
                    x = sum(y * w for y, w in subgroups(model, row, row[3:5]))
                    q = x * (1 - f) + (1 - x) * f
                    term *= q**k * (1 - q) ** (n - k)
                terms.append(term)
            prob *= fmean(terms)
        weights.append(prob)

    def summary(panel, plan):
        vals = sorted(
            (v, w * row[3] * m, row[2])
            for row in panel
            for model, m in zip(p["models"], weights)
            for v, w in subgroups(model, row, plan)
        )
        total = sum(w for _, w, _ in vals)

        def quantile(q):
            remaining = q * total
            for v, w, _ in vals:
                remaining -= w
                if remaining <= 0:
                    return v
            raise ValueError("no mass")

        return [
            sum(v * w for v, w, _ in vals) / total,
            quantile(p["alpha"]),
            quantile(0.5),
            quantile(1 - p["alpha"]),
            sum(w for v, w, _ in vals if v < p["floor"]) / total,
            sum(v * w * g for v, w, g in vals) / sum(w * g for _, w, g in vals),
        ]

    utilities = []
    for plan in p["plans"]:
        mean, tail, _, _, below, rare = summary(p["shifted"], plan)
        utilities.append(0.2 * mean + 0.35 * tail + 0.45 * rare - 0.25 * below)
    return dict(
        prediction=summary(p["regular"], [0, 0]),
        generalization=summary(p["shifted"], [0, 0]) + utilities,
        choice=utilities.index(max(utilities)),
    )


class CohortStressTests(unittest.TestCase):
    def test_noisy_posterior_recovery(self):
        for name, solve in (("wholehuman", _whole), ("population", _population)):
            prior_passes = 0
            for index in range(30):
                with self.subTest(name=name, index=index):
                    p, key = stress.make(name, index, 42)
                    packet = json.loads(json.dumps(p, allow_nan=False))
                    for field in ("reference", "baseline", "seed", "posterior"):
                        self.assertNotIn(field, packet)
                    self.assertEqual(set(stress.evaluate(p, key, key["reference"]).values()), {1.0})
                    scores = stress.evaluate(p, key, solve(packet))
                    self.assertGreater(min(scores.values()), 0.9999)
                    self.assertLess(min(stress.evaluate(p, key, key["baseline"]).values()), 0.6)
                    # A strong ablation gets the exact simulator, but ignores all evidence.
                    simulate = (
                        stress._forecast_whole if name == "wholehuman" else stress._forecast_population
                    )
                    a, b, u = simulate(p, [w / sum(p["prior"]) for w in p["prior"]])
                    prior = dict(prediction=a, generalization=b + u, choice=u.index(max(u)))
                    raw = stress.evaluate(p, key, prior)
                    prior_passes += min(raw.values()) >= 0.6 and fmean(raw.values()) >= 0.8
            self.assertLess(prior_passes, 6)

    def test_missing_or_invalid_answers(self):
        for name in stress.SUITES:
            p, k = stress.make(name, 29, 90)
            self.assertEqual(stress.make(name, 29, 90), (p, k))
            self.assertNotEqual(stress.make(name, 29, 91)[0], p)
            for bad in (
                {},
                {**k["reference"], "choice": False},
                {**k["reference"], "choice": len(p["plans"])},
            ):
                with self.assertRaises(ValueError):
                    stress.evaluate(p, k, bad)
        for index in (False, 30, -1):
            with self.assertRaises(ValueError):
                stress.make("wholehuman", index, 901)
