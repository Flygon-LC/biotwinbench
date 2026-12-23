"""Offline checks of visit alignment, participant separation and aggregate scoring."""

import math
import unittest
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import TemporaryDirectory

from scripts import build_v2_clinical as clinical


def comet(person, when, level):
    meta = {
        "comet_id": person,
        "follow-up time": when,
        "fvc_pp": str(level),
        "dlco_pp": str(2 * level),
        "fvc_raw": "-999",
        "fvc_decline_10": "1",
    }
    genes = (0, 0, 0, 0, level + 2, level + 3)
    return "sample", meta, genes


def pbc(person, day, albumin="4"):
    return {
        "id": person,
        "day": str(day),
        "bili": "2",
        "albumin": albumin,
        "platelet": "200",
        "protime": "10",
        "status": "2",
        "futime": "2000",
    }


class ClinicalPanelTest(unittest.TestCase):
    def test_comet_exact_ids_and_labels(self):
        rows = [
            comet(k, t, i + 1)
            for i, t in enumerate(("Baseline", "4mo", "8mo", "12mo"))
            for k in ("a", "b", "c")
        ]
        del rows[-1][1]["fvc_pp"]
        points = clinical.comet_visits(reversed(rows[:-2] + [rows[-1]]))
        self.assertEqual(set(points), {"a"})
        self.assertEqual(points["a"][0], (1, 2, 3, 4))
        self.assertEqual(points["a"][3], (4, 8, 6, 7))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            clinical.comet_visits(rows + [rows[0]])

    def test_pbc_nearest_visit_selected_before_missingness(self):
        rows = [pbc(k, d) for k in "abcd" for d in (0, 180, 485, 610, 1215)]
        rows.extend([pbc("a", 375, "8"), pbc("a", 355, "5"), pbc("b", 364, "")])
        rows[-3]["status"] = "1"
        rows[-2]["futime"] = "1500"
        # Complete boundary case d. Person c just misses the final window.
        rows[14]["day"] = "1216"
        result = clinical.pbc_visits(reversed(rows))
        self.assertEqual(set(result), {"a", "d"})
        self.assertEqual(result["a"][1], (math.log(2), 5, math.log(200), math.log(10)))
        self.assertEqual(result["d"][1][1], 4)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            clinical.pbc_visits(rows + [rows[0]])

    def test_held_out_data_cannot_move_training_or_scaling(self):
        people = {str(i): [[i + j, 2 * i - j] for j in range(4)] for i in range(11)}
        training, testing = clinical.split("demo", people)
        self.assertEqual((len(training), len(testing)), (5, 6))
        self.assertFalse(set(training) & set(testing))
        self.assertEqual(set(training + testing), people.keys())

        def report():
            return clinical.panel("demo", ["x", "y"], people)

        fit, held = report()
        for k in testing:
            for row in people[k]:
                row[0] += 100
        changed, other = report()
        self.assertEqual(changed, fit)
        self.assertNotEqual(other["moment"], held["moment"])
        for k in training:
            people[k][2][1] -= 70
        updated, still = report()
        self.assertEqual(still, other)
        self.assertNotEqual(updated["moment"], fit["moment"])
        self.assertEqual(updated["mean"], fit["mean"])
        self.assertEqual(updated["sd"], fit["sd"])
        for before, after in zip(fit["moment"][:5], updated["moment"][:5], strict=True):
            self.assertEqual(before[:5], after[:5])

    def test_second_moment_reconstructs_same_person_squared_error(self):
        people = {str(i): [[i], [2 * i], [i - 1], [i + 3]] for i in range(12)}
        _, test = clinical.panel("test", ["x"], people)
        self.assertEqual(set(test), {"names", "n", "moment", "mean", "sd"})
        train, held = clinical.split("test", people)
        base = [r[0] for k in train for r in people[k][:2]]
        mu, sd = fmean(base), pstdev(base)
        self.assertAlmostEqual(test["mean"][0], mu)
        self.assertAlmostEqual(test["sd"][0], sd)
        a = [0.2, -1, 2, 0, -1]
        expected = fmean(
            (0.2 + (2 * people[k][1][0] - people[k][0][0] - people[k][3][0]) / sd) ** 2
            for k in held
        )
        moment = test["moment"]
        actual = sum(
            x * y * moment[i][j] for i, x in enumerate(a) for j, y in enumerate(a)
        )
        self.assertAlmostEqual(actual, expected, places=7)
        self.assertEqual(moment[0][0], 1)
        self.assertEqual(moment, list(map(list, zip(*moment, strict=True))))

    def test_pins_and_degenerate_inputs(self):
        with TemporaryDirectory() as d:
            data = Path(d)
            (data / clinical.lung.MATRIX).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                clinical.build(data, data / "pbcseq.csv")
        fake = {k: [[1]] * 4 for k in ("a", "b")}
        with self.assertRaisesRegex(ValueError, "SD"):
            clinical.panel("demo", ["x"], fake)
        fake["a"] = fake["a"][:3]
        with self.assertRaisesRegex(ValueError, "four complete"):
            clinical.panel("demo", ["x"], fake)
