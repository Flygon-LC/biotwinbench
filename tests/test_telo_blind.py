"""Selection and paired counterfactual regression tests."""

from itertools import product
import json
import math
import unittest

from biotwinbench.challenge import telo_blind as tb
from biotwinbench.challenge.rounds import check, task_for


class BlindGenealogyTests(unittest.TestCase):
    def test_public_recovery_after_row_shuffle(self):
        for seed in (4, 31):
            case, = tb.cases(seed)
            data = json.loads(json.dumps(case.observations))
            data["batches"].reverse()
            answer = tb.solve(data)
            for key, v in case.values.items():
                self.assertAlmostEqual(v, answer[key], delta=case.tolerances[key]/10)
            result = check(case, task_for("telobench", case))
            self.assertTrue(result.pop("oracle"))
            self.assertGreaterEqual(len(result), 9)
            self.assertFalse(any(result.values()))

    def test_seed_stability_and_nontrivial_exchange(self):
        first, = tb.cases(0)
        self.assertEqual(first, tb.cases(0)[0])
        self.assertNotEqual(first.values, tb.cases(1)[0].values)
        stats = first.values
        self.assertGreater(stats["acquired"], 0)
        self.assertGreater(stats["escaped"], 0)
        self.assertLess(stats["acquired"], stats["clear"])
        self.assertLess(stats["escaped"], 1-stats["clear"])

    def test_reject_repeated_calibration(self):
        case, = tb.cases(75)
        data = case.observations
        data["batches"] = data["batches"][:1]*20
        with self.assertRaises(tb._Ambiguous):
            tb.solve(data)

    def test_exhaustive_small_tree(self):
        # Three tips, two forks. Enumerate all 243 joint realizations and
        # repeat the posterior calculation with individual reporting units.
        p = (.1, .7, .2)
        q = tb._normalize([1, 2, 8, 4, 3, 5, 1, 7, 9])
        r = tb._normalize([9, 6, 2, 2, 5, 3, 8, 4, 8])
        tree = (0, (1, 2, r), q)
        rates = [.1, .35, .6]
        cuts = [3, 4, 5]
        zero = selected = 0
        means = [0.]*3
        conditional = [0.]*7
        for f, a, b, c, d in product(range(3), repeat=5):
            prior = p[f]*q[3*a+b]*r[3*c+d]
            before = [f+a, f+b+c, f+b+d]
            after = [f+b, f+a+d, f+a+c]
            unit_rates = [v for v, n in zip(rates, before) for _ in range(n)]
            no_hits = prior*math.prod(1-v for v in unit_rates)
            zero += no_hits
            for i, n in enumerate(before):
                means[i] += n*no_hits
            two_hits = no_hits*math.fsum(v/(1-v)*w/(1-w) for i, v in enumerate(unit_rates)
                                         for w in unit_rates[:i])
            selected += two_hits
            x = sum(s >= t for s, t in zip(before, cuts))
            y = sum(s >= t for s, t in zip(after, cuts))
            for i, value in enumerate((before[2]-before[0], f == 2, x, y, x == 0,
                                       x == 0 < y, y == 0 < x)):
                conditional[i] += two_hits*value
        _, observed, centered = tb._observe(tree, p, rates)
        self.assertAlmostEqual(observed, zero)
        for m, v in zip(means, centered):
            self.assertAlmostEqual(v, (m - math.fsum(means)/3)/zero)
        fields = ("contrast", "founder_two", "affected", "reassigned", "clear", "acquired", "escaped")
        for evaluate in (tb._private, tb._replay):
            result = evaluate(tree, p, rates, cuts)
            self.assertAlmostEqual(result["selected"], selected)
            for name, total in zip(fields, conditional):
                self.assertAlmostEqual(result[name], total/selected)


if __name__ == "__main__":
    unittest.main()
