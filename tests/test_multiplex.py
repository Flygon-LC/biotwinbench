"""Independent short enumerations and public-only recovery checks for multiplex data."""

import json
from itertools import permutations, product
from math import fsum, prod
from random import Random
import unittest
from unittest.mock import patch

from biotwinbench.challenge import histories as h
from biotwinbench.challenge import multiplex as mx
from biotwinbench.challenge.rounds import check, task_for


class TestHistories(unittest.TestCase):
    def setUp(self):
        # Deliberately noncommuting. Enumerate the hidden state path as well
        # as the cue string, independently of the reference matrix routines.
        self.m = {a: [[.1+i/6, .5-i/18], [.13+.06*i, .6-i/9]] for i, a in enumerate(mx.LETTERS)}

    def weight(self, word):
        return fsum(prod(self.m[a][states[i-1]][states[i]] for i, a in enumerate(word))
                    for states in product(range(2), repeat=len(word)))

    def test_stack(self):
        sums = [0.]*3
        for word in product("ABCDE", repeat=5):
            stack = []
            peak = 0
            for a in word:
                if a in "AC":
                    stack.append(a)
                    peak = max(peak, len(stack))
                elif a != "E" and (not stack or stack.pop() != {"B": "A", "D": "C"}[a]):
                    break
            else:
                if not stack:
                    sums[peak] += self.weight(word)
        for cap in range(3):
            self.assertAlmostEqual(h._loops(self.m, 5, cap), sum(sums[:cap+1]))

    def test_telomere_fold_and_cyclic_seam(self):
        sums = [0.]*4
        for pairs in product(("AB", "BA", "CC", "DD", "EE"), repeat=3):
            if any(pairs[i-1] == p == "DD" for i, p in enumerate(pairs)):
                continue
            word = [p[0] for p in pairs] + [p[1] for p in reversed(pairs)]
            sums[pairs.count("EE")] += self.weight(word)
        for cap in range(4):
            self.assertAlmostEqual(h._ends(self.m, 3, cap), sum(sums[:cap+1]))

    def test_preorder_and_height(self):
        # All five plane shapes with four leaves, x denotes a free leaf label.
        shapes = ["BBxxBxx", "AxAxBxx", "AxCBxxx", "CAxBxxx", "CCBxxxx"]
        sums = []
        for shape in shapes:
            total = 0.
            for labels in product("DE", repeat=4):
                it = iter(labels)
                total += self.weight([next(it) if a == "x" else a for a in shape])
            sums.append(total)
        self.assertEqual(h._tree(self.m, 4, 1), 0.)
        self.assertAlmostEqual(h._tree(self.m, 4, 2), sums[0])
        self.assertAlmostEqual(h._tree(self.m, 4, 3), sum(sums))

    def test_cycles_and_multiplicities(self):
        sums = [0.]*5
        for perm in permutations(range(4)):
            if any(i == j for i, j in enumerate(perm)):
                continue
            cycles = []
            unused = set(range(4))
            while unused:
                i = min(unused)
                cycle = []
                while i in unused:
                    cycle.append(i)
                    unused.remove(i)
                    i = perm[i]
                cycles.append(cycle)
            for labels in product("ABC", repeat=4):
                if any(labels[i] == labels[j] for i, j in enumerate(perm)):
                    continue
                sums[max(map(len, cycles))] += prod(self.weight([labels[j] for j in c]) for c in cycles)
        for cap in range(1, 5):
            self.assertAlmostEqual(h._cycles(self.m, 4, cap), sum(sums[:cap+1]))


class TestMultiplex(unittest.TestCase):
    def test_long_unseen_words_after_new_detector_mixing(self):
        rng = Random(1357)
        for d, k in [(6, 2), (5, 3), (6, 3)]:
            data, truth = mx.generate(rng, d, k)
            obs = json.loads(json.dumps(data))
            # Arbitrary new row and column order. Give every detector a
            # different invertible shear, offset and extra rounding error.
            rng.shuffle(obs["readings"])
            for row in obs["readings"]:
                row.reverse()
                for cell in row:
                    beta, bias = rng.uniform(-1, 1), rng.uniform(-2, 2)
                    for record in cell:
                        record[0] = round(record[0]+beta*record[1]+bias, 12)
            inferred = mx.recover(obs)
            for expected, actual in zip(truth, inferred, strict=True):
                for w in ("ABCE", "EDDCB", "BABCDAE", "ABCAABBCCDEE"):
                    def weight(group):
                        value = group[w[0]]
                        for a in w[1:]:
                            value = mx.mul(value, group[a])
                        return mx.trace(value)
                    self.assertAlmostEqual(weight(actual), weight(expected), delta=1e-6)

    def test_unidentifiable_panel_is_rejected(self):
        data, _ = mx.generate(Random(101), 6, 3)
        data["readings"][2] = data["readings"][1]
        with self.assertRaisesRegex(ValueError, "Rank deficient"):
            mx.recover(data)

    def test_equal_trace_labels_are_rejected(self):
        original = mx._population

        def tied(rng, d, index, k):
            system = original(rng, d, index, k)
            if index in equal:
                for i in range(d):
                    system["A"][i][i] = .25
            return system

        for k, equal in [(2, (0, 1)), (3, (0, 1)), (3, (1, 2))]:
            with self.subTest(k=k, equal=equal), patch.object(mx, "_population", tied):
                data, _ = mx.generate(Random(1), 5, k)
                with self.assertRaisesRegex(ValueError, "Indistinguishable populations"):
                    mx.recover(data)
        for k in (1, 4):
            with self.assertRaisesRegex(ValueError, "Unsupported population count"):
                mx._eigenvalues(mx.eye(k))

    def test_retry_advances_only_the_failed_task_and_is_bounded(self):
        def candidate(tid, rng):
            draw = rng.random()
            if tid == "pol_m1" and draw == Random("retry:pol_m1").random():
                raise ValueError("Rank deficient calibration")
            return draw

        reference = Random("retry:pol_m1")
        reference.random()
        with patch.object(h, "_case", candidate):
            attempts = list(h.cases("retry"))
        self.assertEqual(attempts[0], reference.random())
        self.assertEqual(attempts[1], Random("retry:telo_m1").random())
        with patch.object(h, "_case", side_effect=ValueError("Rank deficient")) as retry:
            with self.assertRaisesRegex(ValueError, "pol_m1.*16 attempts"):
                next(h.cases("retry"))
            self.assertEqual(retry.call_count, 16)

    def test_predict_without_short_checks_or_gold(self):
        for case in h.cases("public"):
            data = json.loads(json.dumps(case.observations))
            del data["short"]
            forecast = h.predict(case.id, mx.recover(data), data["n"], data["cap"])
            self.assertEqual(forecast.keys(), case.values.keys())
            for key, actual in forecast.items():
                self.assertAlmostEqual(case.values[key], actual, delta=case.tolerances[key]/100)
            results = check(case, task_for("multiplex", case))
            self.assertTrue(results.pop("oracle"))
            self.assertEqual(len(results), 9)
            self.assertFalse(any(results.values()))
