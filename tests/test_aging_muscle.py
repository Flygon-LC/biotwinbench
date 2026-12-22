"""Check acute readouts, paired site histories and the six unranked controls."""

import json
import math
import unittest

from biotwinbench.simulators import aging
from biotwinbench.simulators import aging_longitudinal as chronic
from biotwinbench.simulators import aging_muscle as muscle

CASE = {
    "age": 45,
    "size0": 90,
    "force0": 79,
    "days": [7, 14, 120],
    "measure": "volume",
    "mode": "usual",
}


class MuscleRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = muscle.simulate(CASE)
        cls.rows = cls.record["trajectory"]
        cls.predictions = muscle.controls(CASE)

    def test_development_only_exponentials_and_gain(self):
        fit = muscle.calibration()
        for rate, post, late in (
            (
                "size_rate",
                (1867 / 1988, 1542.5 / 1682.5),
                (1954 / 1988, 1630.5 / 1682.5),
            ),
            ("strength_rate", (614 / 681, 476 / 545.5), (665 / 681, 548.5 / 545.5)),
        ):
            self.assertAlmostEqual(
                math.exp(-14 * fit[rate]), (2 - sum(late)) / (2 - sum(post))
            )
        size = force = 0
        for age, (b, p, _), (v, u, _) in muscle.DEVELOPMENT:
            case = dict(CASE, age=age, size0=100 * p / b, force0=100 * u / v, days=[14])
            last = muscle.simulate(case, coupled=False)["trajectory"][-1]
            size += last["size"]
            force += last["strength"]
        self.assertAlmostEqual(size, 100 * (1954 / 1988 + 1630.5 / 1682.5))
        self.assertAlmostEqual(force, 100 * (665 / 681 + 548.5 / 545.5))

    def test_control_endpoints(self):
        result = self.predictions
        self.assertEqual(
            set(result),
            {"persistence", "return", "exponential", "frozen", "size_only", "fast"},
        )
        for series in result.values():
            self.assertEqual(list(series), CASE["days"])
        for day in CASE["days"]:
            row = self.rows[day]
            self.assertEqual(result["persistence"][day], (90, 79))
            self.assertEqual(result["return"][day], (100, 100))
            self.assertEqual(result["fast"][day], (row["size"], row["strength"]))
            self.assertEqual(
                result["size_only"][day], (row["size"], result["frozen"][day][1])
            )
            g = (row["peer_functional"] - row["functional"]) / (
                0.1 * self.rows[0]["peer_functional"]
            )
            for j, (loss, rate) in enumerate(
                ((10, "size_rate"), (21, "strength_rate"))
            ):
                self.assertAlmostEqual(result["frozen"][day][j], 100 - loss * g)
                k = self.record["calibration"][rate]
                self.assertAlmostEqual(
                    result["exponential"][day][j], 100 - loss * math.exp(-k * day)
                )

    def test_paired_site_ledger_and_factorization(self):
        json.dumps(self.record, allow_nan=False)
        self.assertEqual(len(self.rows), 121)
        start = self.rows[0]
        self.assertAlmostEqual(start["functional"], start["peer_functional"] * 0.9)
        self.assertAlmostEqual(start["size"], 90)
        self.assertAlmostEqual(start["strength"], 79)
        self.assertLess(self.rows[1]["strength"], self.rows[1]["size"])
        self.assertGreater(max(row["strength"] for row in self.rows), 100)
        for day, row in enumerate(self.rows):
            self.assertEqual(row["day"], day)
            self.assertAlmostEqual(row["size"] * row["quality"] / 100, row["strength"])
            for key in ("flows", "peer_flows"):
                ledger = row[key]
                self.assertAlmostEqual(
                    ledger["arrest_pp"] - ledger["removal_pp"],
                    ledger["change_pp"],
                    delta=1e-10,
                )
                self.assertGreaterEqual(ledger["replacement_pp"], 0)

    def test_chronic_trajectory_unchanged_with_daily_readouts(self):
        # Independent loop without the optional flux ledger or acute readouts.
        age = CASE["age"]
        peer = chronic._birthdays("combined", {age})[age]
        hit = peer.copy()
        i = aging._OFFSETS[muscle.ORGAN]
        hit[i : i + aging._WIDTH] = aging.injure(
            chronic._tissue(hit, muscle.ORGAN), self.record["site_loss_fraction"]
        )
        for day, row in enumerate(self.rows):
            for state, field in ((peer, "peer_functional"), (hit, "functional")):
                self.assertLess(aging._check(state), 1e-10)
                self.assertEqual(state[i], row[field])
            if day < 120:
                peer, hit = (
                    aging._step(
                        age + day / chronic.YEAR,
                        state,
                        1 / chronic.YEAR,
                        chronic.BASELINE,
                        "combined",
                    )
                    for state in (peer, hit)
                )

    def test_shorter_horizon_uses_same_history(self):
        case = dict(CASE, days=[14], mode="aerobic", measure="lean")
        trace = muscle.simulate(case)["trajectory"]
        self.assertEqual(trace, self.rows[:15])
        no_clock = muscle.simulate(case, coupled=False)["trajectory"][-1]
        self.assertEqual(no_clock["clock_days"], 14)
        self.assertAlmostEqual(no_clock["size"], self.predictions["exponential"][14][0])
        self.assertNotAlmostEqual(no_clock["size"], self.rows[14]["size"])
        self.assertEqual(no_clock["flows"], self.rows[14]["flows"])
        self.assertEqual(no_clock["peer_flows"], self.rows[14]["peer_flows"])

    def test_no_site_loss_and_no_perturbation(self):
        for size in (100, 103, math.nextafter(100, 0)):
            case = dict(CASE, size0=size, days=[7])
            run = muscle.simulate(case)
            self.assertEqual(run["site_loss_fraction"], 0)
            for row in run["trajectory"]:
                self.assertEqual(row["functional"], row["peer_functional"])
                self.assertEqual(row["flows"], row["peer_flows"])
            self.assertEqual(muscle.controls(case)["frozen"][7], (size, 79))
        case = dict(CASE, size0=100, force0=100, days=[1, 7])
        for method in muscle.controls(case).values():
            self.assertEqual(method, {1: (100, 100), 7: (100, 100)})

    def test_chronic_step_refinement(self):
        finer = muscle.simulate(CASE, subdivisions=2)["trajectory"]
        for a, b in zip(self.rows, finer, strict=True):
            for key in (
                "size",
                "strength",
                "remaining",
                "functional",
                "peer_functional",
            ):
                self.assertAlmostEqual(a[key], b[key], delta=1e-8)

    def test_validation(self):
        for name, values in (
            ("age", (19, 115, True, 27.5)),
            ("size0", (False, 0, -1, 201, float("inf"))),
            ("force0", (None, 10**400, float("nan"), "90")),
            ("days", (None, [], [True], [0], [121], [2, 1], [4, 4], [3.0])),
            ("mode", ("other",)),
            ("measure", ("force",)),
        ):
            for value in values:
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaises(ValueError),
                ):
                    muscle.simulate({**CASE, name: value})
        for kwargs in ({"subdivisions": True}, {"subdivisions": 3}, {"coupled": 0}):
            with self.assertRaises(ValueError):
                muscle.simulate(CASE, **kwargs)
