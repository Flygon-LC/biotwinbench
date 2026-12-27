import json
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_registry as model
from studies.telomere.registry import margins, replay, verify


class TestRegistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm, cls.dm, cls.cd, cls.ipf = replay.read()
        cls.blocks = [
            model.complete(*t) for t in zip(cls.cm, cls.dm, cls.cd, strict=True)
        ]
        cls.free = model.combine(*cls.blocks)
        cls.full = model.restore(cls.free, cls.cm.sum(0), cls.dm.sum(0), cls.cd.sum(0))
        cls.r = json.loads((Path(replay.ROOT) / "results.json").read_text())

    def test_counts(self):
        self.assertEqual(list(map(len, self.blocks)), [891, 3472])
        self.assertEqual(len(self.full), 14760)
        self.assertEqual(self.r["tables"], 3093552)

    def test_cartesian(self):
        a, b = self.blocks
        direct = {tuple(p + q) for p in a[::50] for q in b[::120]}
        self.assertEqual(direct, set(map(tuple, model.combine(a[::50], b[::120]))))

    def test_no_bad_margins(self):
        m = self.cm.copy()
        m[0, 0, 0, 1] += 1
        with self.assertRaises(ValueError):
            model.complete(m[0], self.dm[0], self.cd[0])
        with self.assertRaises(ValueError):
            model.counts([[1, 2]])
        with self.assertRaises(ValueError):
            model.counts([[3.1, 0.0]])

    def test_all_margins(self):
        for j, b in enumerate(self.blocks):
            t = model.restore(b, self.cm[j], self.dm[j], self.cd[j])
            self.assertTrue((t.sum(2) == self.cm[j]).all())
            self.assertTrue((t.sum(1) == self.dm[j]).all())
            self.assertTrue((t[..., 0].sum(3) == self.cd[j]).all())

    def test_zero_cell(self):
        self.assertEqual(model.rates([[0, 0]])[0], 0.5)
        self.assertAlmostEqual(model.loss([[0, 0], [4, 3]], np.array([0, 0.5])), 0.25)

    def test_micro(self):
        data = [[5, 3], [4, 1]]
        label = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0])
        p = model.rates(data)
        pred = np.repeat(p, [5, 4])
        self.assertAlmostEqual(model.loss(data, p), np.mean((label - pred) ** 2))
        self.assertAlmostEqual(
            model.loss(data, p, True), -np.log(np.where(label, pred, 1 - pred)).mean()
        )

    def test_full_enumeration_null(self):
        d = np.array([[[[2, 2], [3, 0]], [[3, 2], [4, 1]]]])
        totals = [
            sum(x < 2 for x in a) + sum(x < 3 for x in b)
            for a in combinations(range(5), 2)
            for b in combinations(range(7), 3)
        ]
        p = np.mean(np.array(totals) >= 4)
        self.assertAlmostEqual(model.conditional_tail(d)[0], p)
        law = model.stratified_null(d)[0]
        np.testing.assert_allclose(np.bincount(totals) / len(totals), law)

    def test_shared(self):
        rows = self.full[::301, 0]
        fitted = model.shared_fit(rows)
        design = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, 0]])
        for block, p in zip(rows, fitted, strict=True):
            n, e = block.reshape(4, 2).T
            b = np.linalg.solve(design.T @ (n[:, None] * design), design.T @ e)
            np.testing.assert_allclose(design @ b, p.ravel(), atol=1e-13)

    def test_rounding(self):
        self.assertEqual(margins.rounded(282, 28).tolist(), [78, 79, 80])
        self.assertEqual(
            self.r["audit"]["prevalence"]["implied_total_range"], [235, 242]
        )

    def test_certificate(self):
        verify.audit_order(self.r)

    def test_example_completions(self):
        example = self.r["example"]
        t = np.array(example["baseline"])
        for row in example["cases"]:
            w = t.copy()
            shift = (row["short_events"] - t[1, 0, 0, 1]) * np.array([[1, -1], [-1, 1]])
            w[1, :, :, 1] += shift
            w[0, :, :, 1] -= shift
            self.assertTrue((self.full == w).all(axis=(1, 2, 3, 4)).any())
            self.assertTrue((w[..., 1] >= 5).all())
            for axis in range(3):
                np.testing.assert_equal(t.sum(axis), w.sum(axis))
            p = model.rates(w[0].reshape(4, 2))
            self.assertAlmostEqual(model.loss(w[1].reshape(4, 2), p), row["joint"])

    def test_no_false_pass(self):
        for lab in ["replication", "discovery"]:
            self.assertFalse(self.r[lab]["pass"])
            self.assertLess(self.r[lab]["bootstrap_ci"][0], 0)
            self.assertGreater(self.r[lab]["brier"]["over_diagnosis"][0], 0)

    def test_tipping(self):
        a, b = self.cm.sum(0)
        p = model.rates(a)
        constant = model.rates(a.sum(0))
        for swap in [False, True]:
            n = model.first_change(b, p, constant, swap)
            for v in (n - 1, n):
                z = b.copy()
                z[:, 1] += [-v if swap else 0, v]
                self.assertEqual(model.loss(z, p) >= model.loss(z, constant), v == n)

    def test_pair_differences_match_direct_sum(self):
        groups = [[(1, 1), (1, 0), (0, 1), (0, 0), (0, 0)], [(1, 1), (0, 0), (0, 0)]]
        t = np.array(
            [
                [
                    [sum(x == k for x, y in group), sum(y for x, y in group if x == k)]
                    for k in (1, 0)
                ]
                for group in groups
            ]
        )

        def loss(gap):
            return sum(
                ((y - z) - gap * (x - w)) ** 2 / len(group)
                for group in groups
                for (x, y), (w, z) in combinations(group, 2)
            )

        base, diff, upper = model.matched_contrast(t, 0.2)
        self.assertAlmostEqual(base, loss(0))
        self.assertAlmostEqual(base - diff, loss(0.2))
        self.assertAlmostEqual(base, loss(upper))
        for invalid in (-0.1, 2, np.nan):
            with self.assertRaises(ValueError):
                model.matched_contrast(t, invalid)
        single = np.array([[[1, 0], [0, 0]]])
        np.testing.assert_equal(model.matched_contrast(single, 0.2), (0.0, 0.0, 0.0))

    def test_scan_greedy_matches_all_allocations(self):
        from studies.telomere.registry import scans

        for a in range(5):
            for b in range(6):
                sizes = np.array([[3, 1], [1, 4]])
                events = np.array([a, b])
                t = np.array(list(scans.allocations(sizes, events)))
                v = model.matched_contrast(t, 0.25)[1]
                self.assertAlmostEqual(scans.extreme(sizes, events, 0.25)[0], v.min())

    def test_single_and_joint_matches(self):
        from studies.telomere.registry import scans

        r = self.r["scans"]
        for flag in ["uip", "honeycombing"]:
            self.assertGreater(r[flag]["relative_min_pct"], 1.6)
            self.assertLess(r[flag]["conditional_p_max"], 0.001)
            self.assertLess(r["gap"], r[flag]["gap_upper"])
        self.assertLess(r["fixed_size_bootstrap"][0], 0)
        w = np.array(r["cap"]["witness"])
        scans.check_possible(self.cm, self.dm, self.cd, w)
        w[0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            scans.check_possible(self.cm, self.dm, self.cd, w)
        self.assertLess(r["both_5"]["reduction_min"], 0)

    def test_concentration_boundary(self):
        r = self.r["scans"]["cap"]
        v = np.array([r["lower_by_pct"][str(q)] for q in range(25, 101)])
        self.assertTrue((np.diff(v) <= 0).all())
        self.assertGreater(r["strict_below_40_min"], 0)
        w = np.array(r["witness"]).reshape(-1, 2, 2)
        totals = w.sum(1)
        self.assertEqual(max(totals[:, 1] / totals[:, 0]), 0.4)
        drop = model.matched_contrast(w, self.r["scans"]["gap"])[1] / 669
        self.assertAlmostEqual(drop, r["lower_by_pct"]["40"])
        self.assertLess(drop, 0)

    def test_aggregate_scoring_no_cell_event_splits(self):
        from studies.telomere.registry import score_groups as tool

        witness = np.array(self.r["scans"]["cap"]["witness"]).reshape(-1, 2, 2)
        base, delta, _ = model.matched_contrast(witness, float(tool.GAP))
        data = tool.example()
        self.assertAlmostEqual(
            tool.score(data)["pair_error_reduction_pct"], 100 * delta / base
        )
        self.assertLess(tool.score(data)["pair_error_reduction_pct"], 0)
        for x in [
            {"events_in_short": 999},
            {"groups": [[1, 2, 1]]},
            {"events_in_short": True},
            {"groups": []},
            {"id": 1},
            {"groups": [[12, 4, 0]], "events_in_short": 0},
        ]:
            with self.assertRaises(ValueError):
                tool.score({**data, **x})
        with self.assertRaises(ValueError):
            tool.unique([("groups", []), ("groups", [])])
