"""Independent stress oracles and validation of three harder evidence profiles."""

import copy
import graphlib
import itertools
import json
import math
import unittest
from collections import Counter
from statistics import mean

from biotwinbench.discovery import evidence_stress as stress


def _brute(case):
    """Orient all edges blindly, then reject cycles and any collider mismatch."""
    observed = set(case["covariance"])
    target = set(map(tuple, case["colliders"]))
    skeleton = {frozenset(e) for e in case["fixed"] + case["unoriented"]}
    choices = [(edge, edge[::-1]) for edge in case["unoriented"]]
    for arrows in itertools.product(*choices):
        incoming = {node: [] for node in observed}
        for a, b in list(arrows) + case["fixed"]:
            incoming[b].append(a)
        try:
            graphlib.TopologicalSorter(incoming).prepare()
        except graphlib.CycleError:
            continue
        triples = {
            (a, n, b)
            for n in observed
            for a, b in itertools.combinations(sorted(incoming[n]), 2)
            if frozenset([a, b]) not in skeleton
        }
        if triples == target:
            yield tuple(sorted(incoming[case["exposure"]]))


class StressEvidenceTests(unittest.TestCase):
    def test_all_slots_serialize_and_grade(self):
        statuses = set()
        for suite in stress.SUITES:
            for i in range(30):
                public, key = json.loads(json.dumps(stress.make(suite, i, 21), allow_nan=False))
                self.assertEqual((public, key), stress.make(suite, i, 21))
                self.assertTrue({"seed", "gold", "reference", "baseline", "private"}.isdisjoint(public))
                self.assertEqual({1.0}, set(stress.evaluate(public, key, key["reference"]).values()))
                score = stress.evaluate(public, key, key["baseline"])
                self.assertLess(mean(score.values()), 0.8)
                if suite == "unknowns":
                    statuses.update(r["status"] for r in key["reference"]["results"])
        self.assertEqual(statuses, {"contradiction", "ambiguous", "resolved", "measurable"})

    def test_graph_equivalence_search_matches_exhaustion(self):
        for slot in (0, 11, 29):
            public, _ = stress.make("causal", slot, 45)
            for case in public["cases"]:
                complete = Counter(_brute(case))
                self.assertTrue(complete)
                self.assertEqual(Counter(stress._graphs(case)), complete)

    def test_paired_variance_and_between_site_heterogeneity(self):
        # Two unit-variance paired differences with means 0 and 4 give Q=8 and tau²=7.
        mu, tau, p = stress._fit([[4, 10, 10, 2, 2, 0.5], [4, 10, 14, 2, 2, 0.5]])
        self.assertAlmostEqual(mu, 2.0)
        self.assertAlmostEqual(tau, 7.0)
        self.assertAlmostEqual(p, math.erfc(1 / math.sqrt(2)))
        self.assertEqual(stress._fit([[4, 10, 10, 2, 2, 0.5]] * 3), (0.0, 0.0, 1.0))

    def test_joint_holm_stepdown_and_refits(self):
        # Equal site shifts and variance one. With 4 sites, p(1.1) < .05 but > .05/2.
        study = {f"S{i}": {"a": [4, 0, 1.1, 2, 2, 0.5], "b": [4, 0, 1.05, 2, 2, 0.5]} for i in range(4)}
        self.assertEqual(stress._analysis(study)[1], set())
        for row in study.values():
            row["a"][2] = 3
        self.assertEqual(stress._analysis(study)[1], {"a", "b"})
        self.assertEqual(stress._analysis(study, "S0")[1], {"a"})

    def test_shared_fault_changes_optimal_design(self):
        # A and B match past perfectly. For a pair of possible worlds, two
        # different families can be faulty. Even perfectly precise measurements
        # from only two families cannot guarantee discrimination.
        family = ["A", "B", "C"]
        packet = {
            "families": family,
            "history": [[f, 0, 0] for f in family],
            "models": {
                "M1": {"past": [0] * 3, "year20": 4, "future": {"a": 0, "b": 0, "c": 0, "d": 0}},
                "M2": {"past": [0] * 3, "year20": 7, "future": {"a": 2, "b": 2, "c": 2, "d": 2}},
            },
            "probes": {"a": ["A", 0, 1], "b": ["B", 0, 1], "c": ["C", 0, 3], "d": ["C", 0, 2]},
        }
        self.assertEqual(stress._robust(packet), (["M1", "M2"], [4, 7], ["a", "b", "d"]))
        packet["probes"]["c"][1] = packet["probes"]["d"][1] = 1
        self.assertIsNone(stress._robust(packet)[2])
        # All families agree on each model's bias. Distinct nominal forecasts
        # become observationally identical after applying the only feasible bias.
        packet["models"]["M1"]["past"] = [-1] * 3
        packet["models"]["M2"]["past"] = [1] * 3
        packet["probes"]["c"][1] = 0
        self.assertIsNone(stress._robust(packet)[2])

    def test_invalid_outputs_are_not_graded(self):
        for suite in stress.SUITES:
            public, key = stress.make(suite, 10, 14)
            bad = copy.deepcopy(key["reference"])
            record = bad["results"][0]
            if suite == "causal":
                record["graphs"] = True
            elif suite == "replication":
                record["endpoints"]["E0"]["tau2"] = math.nan
            else:
                record["models"] = ["invented"]
            for x in (bad, {}, {"results": []}, None):
                with self.assertRaises(ValueError):
                    stress.evaluate(public, key, x)


if __name__ == "__main__":
    unittest.main()
