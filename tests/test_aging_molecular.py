"""Audit the molecular example against the real driver and the source summaries."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from biotwinbench import cli
from biotwinbench.challenge.aging_program import predictions
from biotwinbench.simulators.aging_molecular import validate

EVALS = Path(__file__).resolve().parents[1] / "evals"


class MolecularTests(unittest.TestCase):
    def test_archived_report(self):
        actual = json.dumps(validate(), indent=2, allow_nan=False) + "\n"
        self.assertEqual(actual, (EVALS / "aging_molecular.json").read_text())
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["aging-molecular"]), 0)
        self.assertEqual(actual, out.getvalue())

    def test_balances_match_driver(self):
        pilot = EVALS / "aging_simulation_v1"
        packet = json.loads((pilot / "packet.json").read_text())
        candidate = json.loads((pilot / "simple.json").read_text())
        balances = validate()["balances"]
        self.assertTrue(balances["same_net_to_9_decimals"])
        for key, value in balances["simple"]["annual"].items():
            self.assertEqual(value, candidate["annual"][key])
        original = predictions(candidate, packet)
        self.assertEqual(sum(map(len, original.values())), 75)
        candidate["annual"].update(balances["alternative"]["annual"])
        rival = predictions(candidate, packet)
        for battery, values in original.items():
            for a, b in zip(values, rival[battery], strict=True):
                self.assertAlmostEqual(a, b, places=9)
        for name, projection in (("simple", original), ("alternative", rival)):
            example = balances[name]
            # Driver reports 40-year positive loss in kb and annual mutations.
            self.assertAlmostEqual(
                -1000 * projection["telomere"][1] / 40,
                example["net"]["telomere_bp_per_year"],
            )
            self.assertAlmostEqual(
                projection["mutations"][1], example["net"]["mutations_per_year"]
            )

    def test_shared_blood_rate_bounds(self):
        blood = validate()["blood"]
        self.assertEqual(
            blood["pbmc"], {"n": 201, "observed": -28, "simple_minus_observed": -2}
        )
        for name, n, change in (
            ("T", 193, -25),
            ("B", 143, -52),
            ("monocyte", 153, -28),
        ):
            row = blood["subsets"][name]
            self.assertEqual((row["n"], row["observed"]), (n, change))
            self.assertEqual(row["simple_minus_observed"], -30 - change)
            self.assertEqual(row["pbmc_minus_observed"], -28 - change)
        self.assertEqual(blood["B_minus_T"], {"observed": -27, "single_blood_rate": 0})
        errors = blood["equal_subset_weight"]
        self.assertAlmostEqual(errors["simple_mae"], 29 / 3)
        self.assertEqual(errors["minimum_shared_mae"], 9)
        self.assertEqual(errors["minimum_shared_max_error"], 13.5)
        self.assertIsNone(blood["telomerase_activity"]["prediction"])

    def test_crypt_transfer_across_mutation_classes(self):
        crypts = validate()["crypts"]
        rows = crypts["groups"]
        self.assertEqual(sum(row["donors"] for row in rows.values()), 13)
        self.assertIsNone(crypts["reference"]["indels_ci95"])
        self.assertIsNone(crypts["fixed_program"]["indel_prediction"])
        for group, sbs, indels in (
            ("POLE L424V", 331, 13),
            ("POLD1 S478N", 152, 44),
            ("POLD1 D316N or L474P", 58, 12),
        ):
            row = rows[group]
            self.assertEqual(row["excess_sbs_per_year"], sbs - 49)
            self.assertEqual(row["excess_indels_per_year"], indels - 1)
            self.assertAlmostEqual(row["indels_from_sbs_fold"], sbs / 49, places=6)
            self.assertAlmostEqual(
                row["transfer_minus_observed"], sbs / 49 - indels, places=6
            )
        errors = crypts["equal_group_weight"]
        self.assertEqual(errors["reference_indel_mae"], 22)
        self.assertAlmostEqual(
            errors["transferred_indel_mae"], (69 - 541 / 49) / 3, places=6
        )
