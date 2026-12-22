"""Exercise the public simulation driver using only the packet and simple control."""

import json
import math
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from biotwinbench.challenge import aging_program as driver

PUBLIC = Path(__file__).resolve().parents[1] / "evals/aging_simulation_v1"


class AgingProgramTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = json.loads((PUBLIC / "packet.json").read_bytes())
        cls.simple = driver.decode((PUBLIC / "simple.json").read_bytes())

    def program(self, **updates):
        answer = deepcopy(self.simple)
        for block, changes in updates.items():
            answer[block].update(changes)
        return driver.Program(answer, self.packet)

    def test_public_inputs_suffice(self):
        self.assertEqual(
            set(self.packet),
            {"track", "task", "packet_id", "rules", "batteries", "visits"},
        )
        for visit in self.packet["visits"]:
            self.assertEqual(set(visit), {"age", "tissue", "sexes", "deficit", "days"})
        for battery in self.packet["batteries"]:
            self.assertEqual(set(battery), {"id", "n", "unit", "label", "tolerance"})
        with (
            patch(
                "builtins.open", side_effect=AssertionError("unexpected file access")
            ),
            patch("io.open", side_effect=AssertionError("unexpected file access")),
        ):
            out = driver.predictions(self.simple, self.packet)
        self.assertEqual(
            {key: len(values) for key, values in out.items()},
            {
                "telomere": 8,
                "mutations": 4,
                "rna": 24,
                "grip": 12,
                "artery": 12,
                "recovery": 15,
            },
        )
        self.assertTrue(
            all(math.isfinite(x) for values in out.values() for x in values)
        )
        for x, expected in zip(out["telomere"], [7.28, 1.2] * 4, strict=True):
            self.assertAlmostEqual(x, expected)
        self.assertEqual(out["mutations"], [30.0] * 4)

    def test_wire_format_and_variable_scopes(self):
        self.assertEqual(driver.decode(b"{}".ljust(32000)), {})
        for raw in (b"{}".ljust(32001), b"\xff", b'{"a":{"x":1,"x":2}}', b"{"):
            with self.assertRaises(ValueError):
                driver.decode(raw)
        for change in (
            {"packet_id": "wrong"},
            {"extra": {}},
            {"hypothesis": " " * 50},
            {"hypothesis": "a" * 1501},
            {"hypothesis": "a" * 45 + "\ud800"},
        ):
            with self.assertRaises(ValueError):
                driver.Program({**self.simple, **change}, self.packet)
        for block, changes in (
            ("initial", {"x": "age"}),
            ("initial", {"x": "tel"}),
            ("annual", {"next_x": "loss"}),
            ("annual", {"repair": "deficit"}),
            ("readout", {"rna": "age"}),
            ("readout", {"grip": "target"}),
            ("daily", {"next_z": "day"}),
            ("daily", {"extra": 0}),
        ):
            with (
                self.subTest(block=block, changes=changes),
                self.assertRaises(ValueError),
            ):
                self.program(**{block: changes})
        self.program(
            radius={b["id"]: 2 * b["tolerance"] for b in self.packet["batteries"]}
        )
        for radius in (0, -1, True, "1", 0.701, math.inf, math.nan):
            with self.assertRaises(ValueError):
                self.program(radius={"telomere": radius})

    def test_simultaneous_accounting(self):
        program = self.program(
            annual={
                "errors": 100,
                "proof": 0.75,
                "repair": 0.2,
                "background": 3,
                "next_y": "x",
            }
        )
        history = program.simulate(0)
        self.assertEqual(list(history), list(range(20, 91)))
        self.assertNotIn("stress", history[90]["blood"])
        first = history[21]["blood"]
        self.assertAlmostEqual(first["tel"], 7.97)
        self.assertAlmostEqual(first["mut"], 423)
        self.assertEqual((first["x"], first["y"]), (1, 0))
        stress = 0.985 * (0.002 + 0.015 * 0.004 + 0.001 / 8 + 0.000002 * 400)
        self.assertAlmostEqual(first["healthy"], 0.985 - stress + 0.003 + 0.0004)
        self.assertAlmostEqual(first["stressed"], 0.01 + stress - 0.004)
        self.assertAlmostEqual(first["arrested"], 0.004 + 0.001 - 0.0002)
        self.assertAlmostEqual(first["vacant"], 0.001 + 0.0002 - 0.0004)
        for rows in history.values():
            for s in rows.values():
                self.assertAlmostEqual(sum(s[k] for k in driver.START[2:6]), 1)
        acute = self.program(daily={"next_z": "z+1", "next_gap": "gap - 0.001*(z+1)"})
        for x, expected in zip(
            acute.acute(first, 0.2, [1, 2, 3]), [0.5, 1.5, 3], strict=True
        ):
            self.assertAlmostEqual(x, expected)

    def test_invalid_stocks_flows_and_readouts(self):
        for block, changes, error in (
            ("initial", {"healthy": 1}, "Cell pools"),
            ("initial", {"arrested": -0.001, "vacant": 0.006}, "Cell pools"),
            ("initial", {"tel": 0}, "Invalid telomere"),
            ("initial", {"tel": 30.01}, "Invalid telomere"),
            ("initial", {"mut": -1}, "mutation stock"),
            ("initial", {"mut": 1e7 + 1}, "mutation stock"),
            ("annual", {"background": 1e7}, "mutation stock"),
            ("annual", {"loss": 9}, "Invalid telomere"),
            ("annual", {"background": -1}, "Negative"),
            ("annual", {"proof": 1.1}, "Fraction"),
            ("annual", {"repair": 1.1}, "Fraction"),
            ("annual", {"stress": 0.986}, "Overspent"),
            ("annual", {"recover": 0.006, "arrest": 0.005}, "Overspent"),
            ("annual", {"clear": 0.0045}, "Overspent"),
            ("annual", {"replace": 0.0011}, "Overspent"),
            ("readout", {"grip": 0}, "Nonpositive"),
            ("readout", {"pwv": -1}, "Nonpositive"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.program(**{block: changes}).simulate(0)

    def test_probes_start_at_45_and_load_is_shared(self):
        program = self.program()
        base = program.simulate(0)
        liver = base[45]["liver"]
        for mode, field, change in (
            ("short", "tel", -0.15 * liver["tel"]),
            ("burden", "mut", 500),
            ("pulse", "arrested", 0.1 * liver["healthy"]),
        ):
            probe = program.simulate(0, mode)
            self.assertEqual(probe[44], base[44])
            self.assertAlmostEqual(probe[45]["liver"][field], liver[field] + change)
            for t, row in probe[45].items():
                expected = liver["load"] + (change / 11 if mode == "pulse" else 0)
                self.assertAlmostEqual(row["load"], expected)
                if t != "liver":
                    self.assertEqual(row[field], base[45][t][field])

    def test_consistency_gates_reject_inactive_paths(self):
        for block, changes, error in (
            ("annual", {"extension": 0}, "Missing flux extension"),
            ("annual", {"proof": 1}, "Inactive error correction"),
            ("annual", {"stress": "healthy*(0.002+0.000002*mut)"}, "response to short"),
            ("annual", {"stress": "healthy*(0.002+0.001/tel)"}, "response to burden"),
            ("readout", {"rna": 0}, "local RNA"),
            ("readout", {"rna": "arrested*1e-9"}, "local RNA"),
            ("readout", {"rna": "arrested*max(x-45,0)"}, "local RNA"),
            ("readout", {"grip": 1}, "remote organ"),
            ("readout", {"pwv": 1}, "remote organ"),
            ("daily", {"next_gap": "gap*(1-0.02*healthy)"}, "muscle recovery"),
            ("daily", {"next_gap": "gap*(1-0.02*muscle*load)"}, "liver recovery"),
            ("daily", {"next_gap": "gap+0.001"}, "deficit outside"),
            ("daily", {"next_gap": -0.001}, "deficit outside"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, error),
            ):
                driver.validate_program(self.program(**{block: changes}))

    def test_prediction_grids_and_averaging(self):
        # Distinct slopes expose a swapped tissue, sex, age band or visit.
        answer = deepcopy(self.simple)
        answer["initial"]["tel"] = "7+female+blood+2*muscle+3*skin+4*fat"
        answer["annual"]["loss"] = "0.04+0.01*female+0.001*(age-20)"
        answer["annual"]["background"] = "age+2*female+blood+2*colon+3*gut+4*liver"
        answer["readout"] = {
            "rna": "x*(female+aorta+2*spleen+3*liver+4*lung+5*muscle+6*colon+7*skin+8*ovary)+arrested",
            "grip": "100 + x*(1+female)*muscle + load",
            "pwv": "10 + (x+female)*aorta + load",
        }
        answer["daily"]["next_gap"] = (
            "gap*(1-0.01*(1+female+muscle+load+deficit+age/100))"
        )
        out = driver.predictions(answer, self.packet)
        program = driver.Program(answer, self.packet)
        runs = [program.simulate(0), program.simulate(1)]
        # Mean annual net loss starts at 0.035 and increases by 0.001 per step.
        losses = [0.035 + year * 0.001 for year in range(40)]
        for i in range(4):
            self.assertAlmostEqual(out["telomere"][2 * i], 8.5 + i - sum(losses[:24]))
            self.assertAlmostEqual(out["telomere"][2 * i + 1], sum(losses))
            self.assertAlmostEqual(
                out["mutations"][i], 30 + fmean(range(20, 70)) + 1 + (i + 1)
            )
        expected = []
        for tissue in (
            "aorta",
            "spleen",
            "liver",
            "lung",
            "muscle",
            "colon",
            "skin",
            "ovary",
        ):
            group = runs[1:] if tissue == "ovary" else runs
            series = [fmean(r[a][tissue]["rna"] for r in group) for a in range(20, 70)]
            for i in (20, 30, 40):
                expected.append(fmean(series[i : i + 10]) - fmean(series[:20]))
        self.assertEqual(out["rna"], expected)
        grip = [
            100 * run[a]["muscle"]["grip"] / run[30]["muscle"]["grip"]
            for run in runs
            for a in (20, 40, 50, 60, 70, 80)
        ]
        self.assertEqual(out["grip"], grip)
        pwv = [fmean(r[a]["aorta"]["pwv"] for r in runs) for a in range(20, 81, 5)]
        self.assertEqual(out["artery"], [100 * x / pwv[2] for x in pwv[:2] + pwv[3:]])
        self.assertEqual(
            [(v["age"], v["sexes"], v["days"]) for v in self.packet["visits"]],
            [
                (23, [0], [14]),
                (60, [0], [14]),
                (38, [0, 1], [11, 91, 185]),
                (36, [1], [7, 30, 90, 180, 365]),
                (36, [0], [7, 30, 90, 180, 365]),
            ],
        )
        expected = []
        for visit in self.packet["visits"]:
            age, tissue = visit["age"], visit["tissue"]
            rates = [
                0.01
                * (
                    1
                    + sex
                    + (tissue == "muscle")
                    + runs[sex][age][tissue]["load"]
                    + visit["deficit"]
                    + age / 100
                )
                for sex in visit["sexes"]
            ]
            for day in visit["days"]:
                expected.append(fmean(100 * (1 - (1 - r) ** day) for r in rates))
        for actual, target in zip(out["recovery"], expected, strict=True):
            self.assertAlmostEqual(actual, target)

    def test_prediction_range_after_indexing(self):
        answer = deepcopy(self.simple)
        answer["readout"]["grip"] = "1e-14 + abs(x-10)*(1+load)"
        with self.assertRaisesRegex(ValueError, "Invalid prediction"):
            driver.predictions(answer, self.packet)
