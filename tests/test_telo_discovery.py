"""Public-only recovery and independent small-system checks for telomere discovery."""

from itertools import product
import json
import math
import unittest

from biotwinbench.challenge import telo_discovery as d
from biotwinbench.challenge.rounds import check, task_for


class TelomereDiscoveryTest(unittest.TestCase):
    def assertSummary(self, expected, actual, tol=1e-7):
        self.assertEqual(expected.keys(), actual.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(value, actual[key], delta=tol, msg=key)

    def test_public_only_recovery_and_controls(self):
        for seed in (0, 3, 17):
            family = d.cases(seed)
            self.assertEqual([c.id for c in family], ["telo_d1", "telo_d2"])
            self.assertLess(len(json.dumps([c.observations for c in family])), 50_000)
            for case, field, decode in zip(family, ("open", "forks"), (d._decode_ring, d._decode_tree)):
                data = json.loads(json.dumps(case.observations))
                del data["checks"]
                data[field].reverse()
                recovered = decode(data)
                self.assertEqual(recovered.keys(), case.values.keys())
                for key, v in case.values.items():
                    self.assertAlmostEqual(v, recovered[key], delta=case.tolerances[key])
                report = check(case, task_for("telobench", case))
                self.assertTrue(report.pop("oracle"))
                self.assertGreaterEqual(len(report), 9)
                self.assertFalse(any(report.values()))

    def test_shorter_public_checkpoints(self):
        ring, tree = d.cases(721)
        for word, reference in ring.observations["checks"]:
            self.assertSummary(reference, d._decode_ring(dict(ring.observations, query=word)))
        for depth, reference in tree.observations["checks"]:
            layers = tree.observations["layers"][:depth]
            self.assertSummary(reference, d._decode_tree(dict(tree.observations, layers=layers)))

    def test_reject_unidentifiable_observations(self):
        ring, tree = d.cases(457)
        for row in ring.observations["open"]:
            row[1] = 1
        with self.assertRaises(d._Underdetermined):
            d._decode_ring(ring.observations)
        for name in tree.observations["probe"]:
            tree.observations["probe"][name] = [.5] * 3
        with self.assertRaises(d._Underdetermined):
            d._decode_tree(tree.observations)

    def test_exhaust_ring_including_wraparound(self):
        # Sum over all closed state paths and end patterns for a six-end ring.
        law = {s: [[[1 + (3*i + 2*j + k*(u+1)) % 7 for j in range(4)]
                    for i in range(4)] for k in range(4)] for u, s in enumerate("abc")}
        mass = first = second = isolated = no_triple = 0
        for marks in product(range(4), repeat=3):
            bits = [int(bool(mark & bit)) for mark in marks for bit in (1, 2)]
            count = sum(bits)
            wrapped = bits + bits[:2]
            cycles = sum(math.prod(law[s][m][states[i]][states[(i+1) % 3]]
                                   for i, (s, m) in enumerate(zip("abc", marks)))
                         for states in product(range(4), repeat=3))
            mass += cycles
            first += count*cycles
            second += count**2*cycles
            isolated += cycles * int(all(sum(wrapped[i:i+2]) < 2 for i in range(6)))
            no_triple += cycles * int(all(sum(wrapped[i:i+3]) < 3 for i in range(6)))
        self.assertSummary(dict(mean=first/mass, variance=second/mass-(first/mass)**2,
                                isolated=isolated/mass, no_triple=no_triple/mass),
                           d._ring_private(law, ["abc"])[0])

    def test_ordered_subtrees_with_absences(self):
        # Terminal sequences are empty, ordinary and short-ordinary
        # with probabilities 1/4, 1/4 and 1/2.
        row = [0.0]*16
        row[0], row[2], row[6] = .25, .25, .5
        data = {"source": 0, "tips": ["p"]*3, "layers": [[["a", 0, 1]]*3]}
        actual = d._tree_private([[1, 0, 0]], {"p": [1, 0, 0]}, {"a": [row]*3}, data, 1)
        self.assertSummary(dict(empty=.25, mean=1.25, variance=.6875, first_short=2/3,
                                sl_bookends=2/3, sl_neighbors=.5, clear=.5), actual)


if __name__ == "__main__":
    unittest.main()
