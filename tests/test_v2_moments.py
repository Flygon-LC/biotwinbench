"""Verify aggregate predictions against direct person-level forecasts."""

import copy
import math
import random
import unittest
from statistics import fmean

from biotwinbench.challenge.v2_moments import clinical, control

CHANNELS = ["x", "y", "z"]
D = len(CHANNELS)
MODEL = {
    "a": [[-0.24, 0.3, 0.1], [-0.2, 0.36, 0.1], [0.05, 0.1, 0]],
    "b": [[0.31, 0.4, 0.09], [-0.21, 0.23, 0.1], [-0.15, 0.1, 0.22]],
    "bias": [0.12, -0.35, 0.11],
}


def samples(seed):
    rng = random.Random(seed)
    return [
        [[rng.gauss(i - t, 1) for i in range(D)] for t in range(4)] for _ in range(40)
    ]


def summarize(people):
    columns = list(
        zip(*([1] + [v for x in row for v in x] for row in people), strict=True)
    )
    return {
        "names": CHANNELS,
        "moment": [
            [fmean(x * y for x, y in zip(col, other, strict=True)) for other in columns]
            for col in columns
        ],
    }


def direct(person, target, masked, diagonal):
    old, now = copy.deepcopy(person[:2])
    if masked:
        old[target] = now[target] = 0
    predictions = []
    for _ in range(2):
        next_state = []
        for i in range(D):
            step = MODEL["bias"][i]
            for j in [i] if diagonal else range(D):
                step += MODEL["a"][i][j] * now[j]
                step += MODEL["b"][i][j] * (now[j] - old[j])
            next_state.append(now[i] + step)
        old, now = now, next_state
        predictions.append(now[target])
    return predictions


def regression(train, inputs, t, i):
    """Independent centered coordinate descent on participant rows."""
    xs = [inputs(p) for p in train]
    means = list(map(fmean, zip(*xs, strict=True)))
    center = fmean(p[t][i] for p in train)
    y = [p[t][i] - center for p in train]
    b = [0.0] * len(means)
    for _ in range(100):
        for j in range(len(b)):
            col = [x[j] - means[j] for x in xs]
            numerator = fmean(
                col[k]
                * (
                    y[k]
                    - sum(b[q] * (x[q] - means[q]) for q in range(len(b)) if q != j)
                )
                for k, x in enumerate(xs)
            )
            b[j] = numerator / (fmean(v**2 for v in col) + 0.25)

    def estimate(p):
        return center + sum(
            w * (v - m) for w, v, m in zip(b, inputs(p), means, strict=True)
        )

    return estimate


def baseline(train, method, masked, i, t):
    def inputs(person):
        return [
            x
            for row in person[:2]
            for j, x in enumerate(row)
            if (method == "ridge" or i == j) and not (masked and i == j)
        ]

    if method in ("ridge", "local"):
        return regression(train, inputs, t, i)

    def forecast(person):
        if masked:
            return 0
        slope = person[1][i] - person[0][i]
        return person[1][i] + (slope * (t - 1) if method == "trend" else 0)

    return forecast


class MomentsTest(unittest.TestCase):
    def setUp(self):
        self.people = samples(42)
        self.panel = summarize(self.people)

    def test_all_masks_and_diagonal_against_explicit_simulation(self):
        for masked in (False, True):
            for diagonal in (False, True):
                before = copy.deepcopy((self.panel, MODEL))
                mse = clinical(self.panel, MODEL, masked=masked, diagonal=diagonal)
                self.assertEqual((self.panel, MODEL), before)
                for i in range(D):
                    vals = [direct(p, i, masked, diagonal) for p in self.people]
                    for h in (0, 1):
                        expected = fmean(
                            (pred[h] - person[h + 2][i]) ** 2
                            for pred, person in zip(vals, self.people, strict=True)
                        )
                        self.assertAlmostEqual(mse[h][i], expected, places=10)

    def test_controls_against_person_level_estimates(self):
        train = samples(4)
        for method in ("persistence", "trend", "local", "ridge"):
            for masked in (False, True):
                mse = control(summarize(train), self.panel, method, masked=masked)
                for t in (2, 3):
                    for i in range(D):
                        forecast = baseline(train, method, masked, i, t)
                        expected = fmean(
                            (forecast(p) - p[t][i]) ** 2 for p in self.people
                        )
                        self.assertAlmostEqual(mse[t - 2][i], expected, places=9)

    def test_late_visits_are_never_inputs(self):
        altered = copy.deepcopy(self.people)
        for p in altered:
            p[2][0] += 100
        changed = summarize(altered)
        for score in [
            lambda p: clinical(p, MODEL),
            lambda p: control(self.panel, p, "ridge"),
        ]:
            original, other = score(self.panel), score(changed)
            self.assertEqual(original[1], other[1])
            self.assertEqual(original[0][1:], other[0][1:])
            self.assertNotEqual(original[0][0], other[0][0])

    def test_invalid_model_and_method(self):
        for patch in (
            {"bias": [math.nan] * D},
            {"bias": [True] * D},
            {"a": []},
            {"m": 0},
        ):
            with self.assertRaises(ValueError):
                clinical(self.panel, MODEL | patch)
        with self.assertRaises(ValueError):
            control(self.panel, self.panel, "best")
        with self.assertRaises(ValueError):
            control(self.panel, self.panel | {"names": CHANNELS[::-1]}, "ridge")

    def test_tiny_roundoff_does_not_create_negative_loss(self):
        panel = summarize([[[1.0] * D] * 4])
        panel["moment"][-1][-1] -= 1e-10
        self.assertEqual(control(panel, panel, "persistence")[-1][-1], 0)
        panel["moment"][-1][-1] = 0
        with self.assertRaises(ValueError):
            control(panel, panel, "persistence")
