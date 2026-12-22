"""Recovery and independent whole-distribution checks for the periodic mosaic."""

import json
import math
import unittest
from collections import defaultdict
from unittest.mock import patch

from biotwinbench.challenge import ont_blind as mosaic
from biotwinbench.challenge.rounds import check, task_for


def _exhaustive(design, weights):
    """Fill the first free site, either color, without using the spectral construction."""
    w, h = design["width"], design["height"]
    index = {tuple(mark): 1 << i for i, mark in enumerate(design["marks"])}
    law = defaultdict(float)

    def visit(remaining, prob, wx, wy, mask):
        if not remaining:
            law[wx % 2, wy % 2, mask, (wx-wy) % 3] += prob
            return
        x, y = min(remaining)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            neighbor = ((x + dx) % w, (y + dy) % h)
            if neighbor not in remaining:
                continue
            if (x+y) % 2:
                bx, by = neighbor
                dx, dy = -dx, -dy
            else:
                bx, by = x, y
            direction = {(1, 0): "E", (-1, 0): "W", (0, 1): "S", (0, -1): "N"}[dx, dy]
            weight = weights.get((by % 2, direction), 1.)
            mark = index.get((bx, by, direction), 0)
            visit(remaining - {(x, y), neighbor}, prob * weight, wx + (bx + dx) // w,
                  wy + (by + dy) // h, mask | mark)

    visit({(x, y) for x in range(w) for y in range(h)}, 1., 0, 0, 0)
    total = math.fsum(law.values())
    return {k: v / total for k, v in law.items()}


class TestOntBlind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        [cls.case] = mosaic.cases(42)

    def test_exhaustive_wrap_and_winding_distribution(self):
        weights = [.931, 1.081, 1.064, .899, .977]
        for width, height in [(4, 4), (4, 6), (6, 4)]:
            marks = [[0, 0, "W"], [1, 1, "N"], [2, 0, "N"], [width-1, height-1, "E"], [2, 2, "S"]]
            design = dict(width=width, height=height, marks=marks)
            expected = _exhaustive(design, dict(zip(mosaic._FREE, weights)))
            for replay in (False, True):
                computed = mosaic._law(weights, design, replay)
                self.assertAlmostEqual(math.fsum(computed.values()), 1.)
                self.assertLessEqual(expected.keys(), computed.keys())
                for k, prob in computed.items():
                    self.assertAlmostEqual(prob, expected.get(k, 0.), places=11)

    def test_recover_from_reordered_public_data(self):
        data = json.loads(json.dumps(self.case.observations, sort_keys=True, allow_nan=False))
        data["comparisons"] = [[b, a, p] for a, b, p in reversed(data["comparisons"])]
        data.pop("checks")
        with (patch.object(mosaic, "_small_weights", side_effect=AssertionError),
              patch.object(mosaic, "_calibrate", side_effect=AssertionError),
              patch.object(mosaic, "_small", side_effect=AssertionError)):
            recovered = mosaic.recover(data)
        for key, v in self.case.values.items():
            self.assertAlmostEqual(v, recovered[key], places=8)
        with self.assertRaises(ValueError):
            mosaic._fit(data["comparisons"][:4])
        data["comparisons"][-1][-1] = .7
        with self.assertRaises(ValueError):
            mosaic._fit(data["comparisons"])

    def test_recovery_drift_rejected_before_scoring_tolerance(self):
        drifted = dict(self.case.values)
        drifted["mean"] += 1e-7
        with patch.object(mosaic, "recover", return_value=drifted):
            with self.assertRaisesRegex(ValueError, "Unstable mosaic recovery"):
                mosaic.cases(42)

    def test_calibration_checks_use_small_sheet(self):
        self.assertEqual(len(mosaic._small()), 272)
        public = self.case.observations
        profile = mosaic._fit(public["comparisons"])
        self.assertLess(profile[0], 1.)
        for row in public["checks"]:
            law = _exhaustive(dict(width=4, height=4, marks=row["marks"]), dict(zip(mosaic._FREE, profile)))
            mean = math.fsum(k[2].bit_count() * p for k, p in law.items())
            pair = math.fsum(p for k, p in law.items() if k[2].bit_count() == 2)
            self.assertAlmostEqual(mean, row["mean"], places=9)
            self.assertAlmostEqual(pair, row["two"], places=9)

    def test_coverage_and_controls(self):
        case = self.case
        self.assertEqual(case.id, "ont_b1")
        self.assertEqual(case, mosaic.cases(42)[0])
        self.assertNotEqual(case.observations, mosaic.cases(43)[0].observations)
        values = case.values
        self.assertAlmostEqual(sum(v for k, v in values.items() if k.startswith("wrap")), 1.)
        self.assertTrue(0 < values["registered"] < 1)
        results = check(case, task_for("ontogenybench", case))
        self.assertTrue(results.pop("oracle"))
        self.assertEqual(len(results), 9)
        self.assertFalse(any(results.values()))


if __name__ == "__main__":
    unittest.main()
