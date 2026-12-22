"""End-to-end checks of the synthetic adult dynamics through the public API."""

import json
import unittest
from statistics import fmean

from biotwinbench.simulators import aging, human_body_engine

POOLS = ("functional", "stressed", "transient", "persistent", "vacant")
INJURY = {"injury_organ": "renal", "injury_age": 37, "injury_fraction": 0.20}
TISSUE_FIELDS = POOLS + (
    "dna_damage",
    "epigenetic_drift",
    "mitochondrial_damage",
    "proteotoxic_stress",
    "autophagy",
    "stem_reserve",
    "matrix_damage",
    "sasp",
    "reserve",
    "capacity",
    "telomere_attrition",
    "repair_signal",
    "inflammatory_signal",
    "nutrient_stress",
)


def _mean(row, field):
    return fmean(t[field] for t in row["tissues"].values())


class AgingDynamicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = aging.simulate()["trajectory"]
        cls.injured = aging.simulate(end_age=42, **INJURY)["trajectory"]

    def test_annual_output_and_tissue_accounting(self):
        reference = human_body_engine.run_human_body_experiment("wildtype_human_aging")
        organs = reference["trajectory"][0]["organs"]
        self.assertEqual(len(organs), 10)
        self.assertEqual([row["age"] for row in self.baseline], list(range(20, 101)))
        for trajectory in (self.baseline, self.injured):
            json.dumps(trajectory, allow_nan=False)
            for row in trajectory:
                self.assertEqual(row["tissues"].keys(), organs.keys())
                self.assertEqual(row["organs"].keys(), organs.keys())
                self.assertNotIn("senescent_load", row["drivers"])
                systemic = row["systemic"]
                for pool in ("persistent", "transient", "vacant"):
                    self.assertAlmostEqual(systemic[f"mean_{pool}"], _mean(row, pool))
                for name, tissue in row["tissues"].items():
                    with self.subTest(age=row["age"], organ=name):
                        self.assertLessEqual(
                            organs[name].keys(), row["organs"][name].keys()
                        )
                        self.assertEqual(
                            tissue["reserve"], row["organs"][name]["reserve"]
                        )
                        self.assertGreaterEqual(min(tissue["fluxes"].values()), 0)
                        for field in TISSUE_FIELDS:
                            self.assertTrue(
                                0 <= tissue[field] <= 1, (field, tissue[field])
                            )
                        self.assertAlmostEqual(
                            sum(tissue[p] for p in POOLS), 1.0, delta=1e-10
                        )

    def test_replay_horizon_and_developmental_handoff(self):
        replay = aging.simulate("baseline", seed=42, end_age=25, arm="original")
        self.assertEqual(replay["trajectory"], self.baseline[:6])
        self.assertEqual([row["age"] for row in replay["development"]], list(range(21)))
        handoff = replay["development"][-1]
        drivers = replay["trajectory"][0]["drivers"]
        self.assertEqual(drivers["telomere_attrition"], handoff["telo_attrition"])
        self.assertEqual(drivers["somatic_mutation_load"], handoff["somatic_mut"])
        self.assertEqual(drivers["nad_pool"], handoff["nad_pool"])
        for kwargs in ({"seed": 43}, {"arm": "reciprocal"}):
            with self.subTest(**kwargs):
                other = aging.simulate(end_age=25, **kwargs)["trajectory"]
                self.assertNotEqual(other[0]["tissues"], self.baseline[0]["tissues"])
                self.assertNotEqual(other[-1]["organs"], self.baseline[5]["organs"])

    def test_early_and_late_baseline(self):
        early, late = self.baseline[5], self.baseline[-1]
        for field in ("persistent", "dna_damage", "matrix_damage"):
            self.assertGreater(_mean(late, field), _mean(early, field), field)
        for field in ("functional", "stem_reserve", "reserve"):
            self.assertLess(_mean(late, field), _mean(early, field), field)

    def test_default_injury_does_not_preserve_structural_reserve(self):
        # A temporary capacity loss must not automatically reduce the amount
        # of organ structure subject to attrition and confer a later advantage.
        for organ in self.baseline[0]["organs"]:
            hit = aging.simulate(injury_organ=organ)["trajectory"]
            for age in range(50, 101):
                with self.subTest(organ=organ, age=age):
                    self.assertLessEqual(
                        hit[age - 20]["organs"][organ]["reserve"],
                        self.baseline[age - 20]["organs"][organ]["reserve"] + 1e-12,
                    )

    def test_local_event_transfers_functional_pool_once(self):
        index = 37 - 20
        self.assertEqual(self.injured[:index], self.baseline[:index])
        control = self.baseline[index]["tissues"]["renal"]
        hit = self.injured[index]["tissues"]["renal"]
        amount = 0.20 * control["functional"]
        self.assertAlmostEqual(control["functional"] - hit["functional"], amount)
        self.assertAlmostEqual(hit["stressed"] - control["stressed"], 0.70 * amount)
        self.assertAlmostEqual(hit["vacant"] - control["vacant"], 0.30 * amount)
        self.assertLess(hit["reserve"], control["reserve"])
        for pool in ("persistent", "transient"):
            self.assertEqual(hit[pool], control[pool])
        # Measure the residual deficit against an uninjured peer of the same age.
        for row in self.injured[index + 1 :]:
            peer = self.baseline[row["age"] - 20]["tissues"]["renal"]
            deficit = peer["functional"] - row["tissues"]["renal"]["functional"]
            self.assertLess(deficit, amount)

    def test_local_injury_at_handoff_on_single_year_run(self):
        run = aging.simulate(
            "local_injury", injury_age=20, end_age=20, injury_fraction=1
        )
        self.assertEqual(
            run["injury"], {"age": 20, "organ": "integumentary_sensory", "fraction": 1}
        )
        (row,) = run["trajectory"]
        hit = row["tissues"]["integumentary_sensory"]
        self.assertEqual(hit["functional"], 0)
        self.assertAlmostEqual(sum(hit[p] for p in POOLS), 1)

    def test_remote_feedback_follows_local_event(self):
        index = 37 - 20
        for name, tissue in self.injured[index]["tissues"].items():
            if name != "renal":
                for pool in POOLS:
                    self.assertEqual(
                        tissue[pool], self.baseline[index]["tissues"][name][pool]
                    )
        control, later = self.baseline[index + 1], self.injured[index + 1]
        self.assertGreater(
            later["systemic"]["inflammation"], control["systemic"]["inflammation"]
        )
        remote, peer = (row["tissues"]["pulmonary"] for row in (later, control))
        self.assertGreater(remote["inflammatory_signal"], peer["inflammatory_signal"])
        self.assertLess(remote["functional"], peer["functional"])

        # The injury contrast should attenuate when the circulating signal is disabled.
        def remote_signal(**kwargs):
            run = aging.simulate(
                "no_circulating_sasp", change_age=37, end_age=38, **kwargs
            )
            return run["trajectory"][-1]["tissues"]["pulmonary"]["inflammatory_signal"]

        muted = remote_signal(**INJURY) - remote_signal()
        self.assertLess(
            abs(muted), remote["inflammatory_signal"] - peer["inflammatory_signal"]
        )

    def test_impaired_clearance_and_repair(self):
        clearance = aging.simulate("impaired_clearance", end_age=80)["trajectory"]
        repair = aging.simulate("impaired_repair", end_age=80)["trajectory"]
        start = 50 - 20
        for run, flux in ((clearance, "clear_persistent"), (repair, "repair")):
            self.assertEqual(run[:start], self.baseline[:start])
            # The setting takes effect at the birthday, before any sites move.
            for name, tissue in run[start]["tissues"].items():
                peer = self.baseline[start]["tissues"][name]
                for pool in POOLS:
                    self.assertEqual(tissue[pool], peer[pool])
                self.assertLess(tissue["fluxes"][flux], peer["fluxes"][flux])
        base = self.baseline[80 - 20]["systemic"]
        slow = clearance[-1]["systemic"]
        weak = repair[-1]["systemic"]
        self.assertLess(slow["immune_clearance"], base["immune_clearance"])
        self.assertGreater(slow["mean_persistent"], base["mean_persistent"])
        self.assertGreater(weak["mean_vacant"], base["mean_vacant"])

    def test_reduced_secretory_signaling(self):
        run = aging.simulate("reduced_secretory_signaling", end_age=80)["trajectory"]
        self.assertEqual(run[: 50 - 20], self.baseline[: 50 - 20])
        reduced, control = run[-1], self.baseline[80 - 20]
        self.assertLess(_mean(reduced, "sasp"), _mean(control, "sasp"))
        self.assertLess(
            reduced["systemic"]["inflammation"], control["systemic"]["inflammation"]
        )

    def test_step_refinement(self):
        def states(rows):
            return [
                t[f] for row in rows for t in row["tissues"].values() for f in POOLS
            ]

        def distance(left, right):
            return max(abs(a - b) for a, b in zip(left, right, strict=True))

        coarse = states(
            aging.simulate(steps_per_year=6, end_age=42, **INJURY)["trajectory"]
        )
        medium = states(self.injured)
        fine = states(
            aging.simulate(steps_per_year=24, end_age=42, **INJURY)["trajectory"]
        )
        self.assertLess(distance(medium, fine), distance(coarse, medium))
        self.assertLess(distance(medium, fine), 1e-6)

    def test_invalid_inputs(self):
        for kwargs in (
            {"scenario": "unknown"},
            {"arm": "unknown"},
            {"seed": -1},
            {"seed": True},
            {"end_age": 19},
            {"end_age": 40.5},
            {"end_age": 116},
            {"steps_per_year": 0},
            {"steps_per_year": True},
            {"change_age": 19},
            {"change_age": 37.5},
            {"mechanisms": {}},
            {"scenario": "impaired_repair", "mechanisms": aging.Mechanisms()},
            {"injury_organ": "unknown"},
            {"injury_organ": "renal", "injury_age": 19},
            {"injury_organ": "renal", "injury_age": 45, "end_age": 40},
            *(
                {"injury_organ": "renal", "injury_fraction": f}
                for f in (-0.1, 1.1, True, float("nan"), float("inf"))
            ),
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                aging.simulate(**kwargs)
