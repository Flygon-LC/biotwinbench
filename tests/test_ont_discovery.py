"""Public-only replay and identifiability checks for the two discovery tasks."""

import json
import unittest
from random import Random
from unittest.mock import patch

from biotwinbench.challenge import ont_discovery as od
from biotwinbench.challenge.rounds import check, task_for


class TestOntDiscovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree, cls.field = od.cases(42)

    def test_roundtrip_without_generator(self):
        self.assertEqual(["ont_d1", "ont_d2"], [self.tree.id, self.field.id])
        self.assertEqual(od.cases(42), [self.tree, self.field])
        for c, other in zip((self.tree, self.field), od.cases(43), strict=True):
            self.assertNotEqual(c.observations, other.observations)
            self.assertEqual(c.values.keys(), other.values.keys())
            self.assertEqual(c.values.keys(), c.recovered.keys())
            self.assertGreaterEqual(len(c.train), 5)
            results = check(c, task_for("ontogenybench", c))
            self.assertTrue(results.pop("oracle"))
            self.assertTrue(results and not any(results.values()))
        bundle = json.dumps([self.tree.observations, self.field.observations], allow_nan=False,
                            sort_keys=True, separators=(",", ":"))
        self.assertLess(len(bundle.encode()), 50_000)
        first, second = json.loads(bundle)
        first["rows"].reverse()
        with (patch.object(od, "_forward_tree", side_effect=AssertionError),
              patch.object(od, "_tree_gold", side_effect=AssertionError),
              patch.object(od, "_field_gold", side_effect=AssertionError),
              patch.object(od, "_field_data", side_effect=AssertionError)):
            for c, got in ((self.tree, od.recover_tree(first)), (self.field, od.recover_field(second))):
                for k, value in c.values.items():
                    self.assertAlmostEqual(value, got[k], delta=c.tolerances[k] / 100)

    def test_detector_basis_predicts_unseen_trees(self):
        rng = Random(101)
        observe = od._forward_tree(rng)
        panel = od._tree_data(rng, observe)
        infer = od._tree_inverse(panel)
        novel = ["KKJabcJcb", "JKbaJab", "JKKabKcaJab"]
        for t in novel:
            self.assertNotIn(t, {row[0] for row in panel["rows"]})
            for fitted, true in zip(infer(t), observe(od._parse(t)), strict=True):
                self.assertAlmostEqual(fitted, true, places=9)
        # Removing all information about one transition cannot leave a valid model.
        panel["rows"] = [row for row in panel["rows"] if "J" not in row[0]]
        with self.assertRaises(ValueError):
            od._tree_inverse(panel)

    def test_category_capture_and_founder_correlation(self):
        y = self.tree.values
        self.assertAlmostEqual(y["covariance"], y["joint"] - y["first_e"] * y["second_l"])
        self.assertGreater(abs(y["covariance"]), 9 * self.tree.tolerances["covariance"])
        late = y["joint"] / y["first_e"]
        before = [1 - late - y["conditional_r"], late, y["conditional_r"]]
        weighted = [p*w for p, w in zip(before, self.tree.observations["capture"])]
        self.assertAlmostEqual(weighted[1] / sum(weighted), y["captured_l"])

    def test_orientation_and_mixture_identification(self):
        panel, transfers, probs, proportions = od._field_data(Random(107))
        u, v, fit_weights, spectra = od._field_inverse(panel)
        for actual, fitted in zip(probs + proportions, [u, v, *fit_weights], strict=True):
            self.assertAlmostEqual(actual, fitted, places=11)
        for truth, recovered in zip(transfers, spectra, strict=True):
            for key in ("A", "B"):
                for a, b in zip(truth[key], od._spatial(recovered[key]), strict=True):
                    self.assertAlmostEqual(a, b, places=9)

    def test_sparse_checks_and_order_reversal(self):
        panel = self.field.observations
        for row in panel["checks"]:
            replay = od.recover_field({**panel, "query": row})
            for key in ("total", "moment"):
                self.assertAlmostEqual(replay[key], row[key], places=8)
        query = panel["query"]
        reversed_query = dict(query, word=query["word"][::-1])
        y = od.recover_field(dict(panel, query=reversed_query))
        self.assertAlmostEqual(y["origin"], self.field.values["reversed_origin"], places=9)
        self.assertAlmostEqual(y["covariance"], self.field.values["covariance"], places=9)
        self.assertGreater(abs(y["origin"] - y["reversed_origin"]), .00049)


if __name__ == "__main__":
    unittest.main()
