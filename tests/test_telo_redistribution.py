"""Distribution and calibration checks on artificial examples and archived summaries."""

import itertools
import json
import tempfile
import unittest
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_redistribution as model
from studies.telomere.redistribution import (
    calibration,
    certificate,
    check_curve,
    contrast,
    demo,
    evaluate,
    replay,
    sources,
    tradeoff,
    window,
)


class TestDistribution(unittest.TestCase):
    def setUp(self):
        self.q = np.array([1 + model.GRID + v for v in (0.5, 1.0, 1.5)])
        self.model = model.Distribution(self.q)

    def test_synthetic_shift(self):
        z = np.arange(0.0, 4.0, 0.13)
        signals = self.model.changes(2.2, 2.1, z)
        for k in ["shift", "spread"]:
            np.testing.assert_allclose(signals[k], signals["transport"], atol=1e-10)
        self.assertTrue((signals["transport"] >= -1e-12).all())
        self.assertTrue((signals["unchanged"] == 0).all())

    def test_scale_velocity(self):
        fit = model.Distribution(np.array([model.GRID * v for v in (3.0, 4.0, 5.0)]))
        out = model.response(fit)
        np.testing.assert_allclose(out["transport"], [0.25, 0.5])
        np.testing.assert_allclose(out["spread"], out["transport"])

    def test_nonnegative(self):
        for mu in [0.01, 0.1, 1.0, 5.0, 100.0]:
            for q in self.model.predict(mu).values():
                self.assertGreaterEqual(q.min(), 0)
                self.assertTrue((np.diff(q) >= 0.0).all())
                self.assertAlmostEqual(q.mean(), mu)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            model.locations(np.arange(3), np.ones((4, 3)))
        with self.assertRaises(ValueError):
            model.Distribution(self.q[:, ::-1])
        with self.assertRaises(ValueError):
            model.population_mean(-1)
        with self.assertRaises(ValueError):
            model.floor_response(3, np.array([1]), 2)
        with self.assertRaises(ValueError):
            model.truncate_change(0.1, 0.4, 0.3, 0.3)

    def test_conditional_change(self):
        # Baseline fractions .2 at cutoff and .6 at x, later .4 and .8.
        self.assertAlmostEqual(
            model.truncate_change(0.2, 0.4, 0.2, 0.8), 0.4 / 0.6 - 0.4 / 0.8
        )
        self.assertAlmostEqual(model.truncate_change(0.2, 0.4, 0.2, 0.8, 0.0), 0.2)

    def test_integration(self):
        x = np.array([0, 1, 2])
        y = np.array([0.0, 0.02, 0.0])
        self.assertAlmostEqual(window.area(x, y), 20.0)
        self.assertAlmostEqual(window.area(x, y, 0.5, 1.5), 15.0)

    def test_uncertainty(self):
        a = np.arange(15.0)
        b = a[::-1] + 1
        info = contrast.bounds(a, b)
        self.assertAlmostEqual(info["narrow"]["se"], 0.0)
        self.assertAlmostEqual(info["wide"]["se"], np.std(a - b, ddof=1) / np.sqrt(15))

    def test_floor(self):
        x = np.array([[6.0, 0.4], [4.0, 0.2], [3.0, 0.1]])
        forecasts = model.paired_controls(x, 5.0, np.array([3.0, 3.5]))
        np.testing.assert_allclose(forecasts["estimated_floor"], [1 / 3, 0.5])
        self.assertNotEqual(forecasts["refit"][0], forecasts["estimated_floor"][0])


class TestCalibration(unittest.TestCase):
    def test_perfect(self):
        x = [[1, 2, 1, 4], [3, 2, 9, 4], [2, 1, 4, 1]]
        for offset in [False, True]:
            self.assertEqual(check_curve.analyze(x, offset)["ratio"], 0)

    def test_ties(self):
        q = check_curve.analyze([[1, 1, 4, 2], [2, 2, 5, 2]])
        self.assertEqual(q["sse"], 13)
        alts = list(certificate.refinements(np.array([[1, 1], [2, 2]])))
        self.assertEqual(len(alts), 4)

    def test_order_constraint(self):
        # The two intervals are nested, so losses (1,3) cannot both be fitted.
        q = check_curve.analyze([[3, 1, 2, 1], [2, 1, 4, 1]])
        self.assertEqual(q["sse"], 2)
        self.assertEqual(q["ratio"], 1)

    def test_offset(self):
        x = [[3, 2, 2, 3], [2, 1, 1, 3], [1, 2, 1, 5]]
        self.assertGreater(check_curve.analyze(x)["ratio"], 0.0)
        self.assertEqual(check_curve.analyze(x, True)["ratio"], 0.0)

    def test_sign(self):
        pairs = [[2, 1, 1, 4], [3, 1, 1, 2]]
        q = check_curve.analyze(pairs)
        self.assertEqual(q["opposite"], 2)
        self.assertEqual(q["sse"], 10)

    def test_monotone_relabel(self):
        rows = [[5, 1, 2, 4], [3, 2, 1, 4], [1, 4, 4, 8], [4, 3, 8, 4]]
        self.assertEqual(
            check_curve.analyze(rows),
            check_curve.analyze([[a**3, b**3, x, y] for a, b, x, y in rows]),
        )

    def test_exact_file(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name) / "input.csv"
            p.write_text(",".join(check_curve.FIELDS) + "\n2,1,4,3.02\n1,2,2,3\n")
            a = check_curve.records(p)
            self.assertEqual(a[0][-1], Q(151, 50))
            self.assertEqual(check_curve.analyze(a)["sse"], Q(1, 5000))

    def test_loss_floor(self):
        vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = certificate.lower(5, 4, 2, vals.mean(), vals.std(ddof=1))
        for ix in itertools.combinations(vals, 2):
            self.assertLessEqual((b["rmse_bp"] / 1000) ** 2, sum(v * v for v in ix) / 4)

    def test_training_only(self):
        rng = np.random.default_rng(891)
        x = rng.normal(size=(12, 2))
        y = rng.normal(size=(12, 2))
        reference = calibration.holdout(x, y)
        x[0, 1] += 250
        other = calibration.holdout(x, y)
        for k in ("early", "own", "wrong_later", "wrong_both", "constant"):
            self.assertAlmostEqual(reference[k][0], other[k][0])
        self.assertNotEqual(reference["joint"][0], other["joint"][0])

    def test_all_small_targets(self):
        # Two nested columns. Brute-force integer and half-integer optima suffice.
        for a, b in itertools.product(range(-2, 4), repeat=2):
            if a == b:
                continue
            best = min(
                (a - x - y) ** 2 + (b - y) ** 2
                for x, y in itertools.product(np.arange(0, 5.5, 0.5), repeat=2)
            )
            q = check_curve.analyze([[3, 1, a, 0], [2, 1, b, 0]])
            self.assertAlmostEqual(float(q["sse"]), best)


class TestStudy(unittest.TestCase):
    def test_digests(self):
        for module, name in [
            (evaluate, "PLAN"),
            (calibration, "CALIBRATION"),
            (certificate, "CERTIFICATE"),
            (window, "WINDOW"),
            (contrast, "CONTRAST"),
            (tradeoff, "TRADEOFF"),
        ]:
            self.assertEqual(
                sha256((sources.HERE / (name + ".md")).read_bytes()).hexdigest(),
                module.PLAN,
            )

    def test_demo(self):
        self.assertEqual((sources.HERE / "demo.html").read_text(), demo.render())
        self.assertFalse(replay.matches(False, 0))

    def test_two_calculations(self):
        def read(k):
            return json.loads((sources.HERE / (k + ".json")).read_text())

        for k in ["to_blot", "to_qpcr"]:
            exact = read("certificate")[k]
            approx = read("calibration")["raw"][k]
            for mode in ("static", "offset"):
                self.assertAlmostEqual(
                    float(Q(exact[mode]["ratio"])), approx[mode]["fraction"]
                )
            self.assertAlmostEqual(
                approx["static"]["fraction"] / exact["static"]["mean_only_fraction"],
                read("tradeoff")[k]["vs_constant"]["100"],
            )


if __name__ == "__main__":
    unittest.main()
