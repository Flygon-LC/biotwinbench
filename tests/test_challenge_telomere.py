"""Regression checks for the inverse telomere family."""

import json
import unittest

from biotwinbench.challenge import telomere as model


class TestTelomereChallenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.family = model.cases(513)

    def test_public_recovery_and_shortcuts(self):
        decoders = [model._decode_exchange, model._decode_pedigree, model._decode_branches]
        self.assertEqual([c.id for c in self.family], ["telo_x19", "telo_x20", "telo_x21"])
        for case, decode in zip(self.family, decoders, strict=True):
            with self.subTest(case=case.id):
                data = json.loads(json.dumps(case.observations))
                data["panel"].reverse()
                recovered = decode(data)
                self.assertEqual(recovered.keys(), case.values.keys())
                self.assertEqual(recovered, case.recovered)
                for key, v in case.values.items():
                    self.assertAlmostEqual(recovered[key], v, delta=case.tolerances[key])
                self.assertTrue(any(abs(case.values[k] - v) > case.tolerances[k]
                                    for k, v in case.shortcut.items()))
                self.assertGreaterEqual(len(case.train), 5)
                for x, y in case.train:
                    self.assertEqual(len(x), len(case.query))
                    self.assertNotEqual(x, case.query)
                    self.assertGreaterEqual(len(y), 2)
                    self.assertLessEqual(y.keys(), case.values.keys())

    def test_seed_replay_and_non_degenerate_queries(self):
        self.assertEqual(model.cases(513), self.family)
        second = model.cases(514)
        for group in (self.family, second):
            exchange, pedigree, branching = group
            initial = exchange.observations["ends"]
            v = exchange.values
            self.assertGreater(v["mean"], sum(initial) / 92)
            self.assertLess(v["short_q05"], min(initial))
            self.assertAlmostEqual(v["mean"] * 92 + v["removed"], sum(initial) + 6 * 5 * 92)
            self.assertNotEqual(pedigree.values["LRL_mean"], pedigree.values["RLR_mean"])
            self.assertGreater(branching.values["retired"], 0)
            self.assertGreater(branching.values["remaining"], 0)
        for c, other in zip(self.family, second, strict=True):
            self.assertNotEqual(c.observations, other.observations)
            self.assertNotEqual(c.values, other.values)

    def test_reject_inconsistent_or_ambiguous_observations(self):
        exchange, pedigree, branches = (json.loads(json.dumps(c.observations)) for c in self.family)
        exchange["low_probe"][0][1] = -1
        pedigree["panel"] = [r for r in pedigree["panel"] if r["x"][0] == 0]
        branches["panel"] = [r for r in branches["panel"] if r["x"][-1] == 5]
        for decoder, data in ((model._decode_exchange, exchange), (model._decode_pedigree, pedigree),
                              (model._decode_branches, branches)):
            with self.assertRaises(model._AmbiguousPanel):
                decoder(data)

    def test_exchange_reciprocity_and_trimming(self):
        # Each pair moves 10 units. Extension brings the two ends to
        # 95 and 115, and half the excess of 5 is rounded down to 2.
        ends = [100] * 92
        params = (1, 25, 110, 2)
        for s, expected in enumerate([(95, 113), (113, 95)]):
            child, loss = model._daughter(ends, 1, s, 4, 5, params)
            self.assertEqual((child[0], child[47]), expected)
            self.assertEqual(loss, 92)
        self.assertEqual(model._exchange(ends, (1, 4, 5), params),
                         dict(mean=104, variance=81, short_q05=95, removed=92, low_share=0))

    def test_untagged_child_retains_distal_history(self):
        # Condition on an untagged prefix. Its expected size is seven.
        # The tagged suffix survives five out of six crossover choices.
        data = {
            "founder": [[1, [[80, 8]] * 12], [0, [[100, 0]] * 12]],
            "partners": [[0, [[120, 0]] * 12]],
            "kernels": [[1] * 6],
        }
        res = model._pedigree(data, [[0, 0, 0]], (4, 2, 1, 4, 0))
        self.assertEqual(res, dict(mean=103, memory=35/24, shortest=76, early=5/6))

    def test_fusion_counters_include_retired_daughters(self):
        # Four identical founders at shutoff. The four grandchildren per
        # founder have debts (6,2), (4,5), (4,5), (2,8). At a small test cap
        # of 8 the last pair contributes to all spectra before retirement.
        stats = model._branches([0, 6, 2, 4], (2, 1, 3, 4, 0, 8))
        self.assertEqual(stats, dict(lead_lead=328, lag_lag=540, mixed=600, chromatid=68,
                                     retired=4, remaining=12, fragile=12))


if __name__ == "__main__":
    unittest.main()
