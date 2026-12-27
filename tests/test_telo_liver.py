"""Synthetic populations only."""

import unittest
from dataclasses import replace

import numpy as np

from biotwinbench.simulators.telomere_liver import (
    Cohort,
    Holdout,
    NoComparisons,
    RiskSets,
    host_scores,
    source_slope,
)


class LiverTest(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(51)
        plate = np.repeat(np.arange(6), 5)
        n = len(plate)
        self.ct = r.normal(size=(n, 2))
        v = self.ct[:, 1] - self.ct[:, 0] + plate * 0.1
        u = r.normal(size=n)
        self.a = Cohort(
            np.tile([1.0, 2, 2, 4, 7], 6),
            np.tile([1.0, 1, 0, 1, 1], 6),
            plate,
            r.normal(size=(n, 3)),
            u,
            v,
            np.exp(u - v),
        )

    def test_distinct_comparisons(self):
        h = Holdout(self.a)
        self.assertEqual(len(h.i), 6 * (4 + 2 + 1))
        self.assertTrue(np.all(self.a.time[h.i] < self.a.time[h.j]))
        self.assertTrue(np.all(self.a.batch[h.i] == self.a.batch[h.j]))

    def test_exclusion(self):
        for across in [False, True]:
            h = Holdout(self.a, across=across)
            masks = []
            for keep, tr, te in h.splits:
                masks.append(te)
                self.assertFalse(np.any(keep[h.i[te]] | keep[h.j[te]]))
                self.assertTrue(np.all(keep[h.i[tr]] & keep[h.j[tr]]))
                self.assertFalse(set(self.a.batch[keep]) & set(self.a.batch[~keep]))
            np.testing.assert_array_equal(np.sum(masks, axis=0), 1)

    def test_unseen_batch(self):
        h = Holdout(self.a)
        before = h.predictions()[0]
        mask = self.a.batch == 1
        # A third reading on the test plate cannot change its first pair.
        r = self.a.ratio.copy()
        r[9] *= 1e8
        after = Holdout(replace(self.a, ratio=r)).predictions()[0]
        for k in before:
            pos = np.flatnonzero(mask[h.i])[0]
            self.assertAlmostEqual(before[k][pos], after[k][pos])

    def test_missing_plate(self):
        h = Holdout(self.a)
        counts = np.ones(len(h.groups))
        counts[2] = 0
        left = h.evaluate(copies=counts)
        right = Holdout(self.a.select(self.a.batch != 2)).evaluate()
        for k in left:
            self.assertAlmostEqual(left[k]["error"], right[k]["error"])

    def test_few_groups(self):
        h = Holdout(self.a)
        with self.assertRaises(NoComparisons):
            h.predictions(copies=(h.groups == 1).astype(int))
        with self.assertRaises(ValueError):
            h.predictions(copies=h.groups + 0.1)
        with self.assertRaises(NoComparisons):
            Holdout(replace(self.a, status=np.zeros(len(self.a.time))))

    def test_ct_cancels(self):
        a = host_scores(Holdout(self.a), self.ct, -0.25)
        self.assertAlmostEqual(a["difference"]["error"], a["nearby"]["error"])
        with self.assertRaises(ValueError):
            host_scores(Holdout(self.a), self.ct[::-1], -0.25)

    def test_slope_replication(self):
        data = np.array([[1, 1, 0.7], [2, 0, 0.8], [4, 1, 0.2], [5, 0, 0.5]])
        n = np.array([2, 1, 0, 3])
        self.assertAlmostEqual(
            source_slope(data, n),
            source_slope(np.repeat(data, n, axis=0), np.ones(sum(n))),
        )

    def test_plate_permutation(self):
        b = self.a.permute(np.random.default_rng(29))
        np.testing.assert_allclose(b.tumor - b.nearby, np.log(b.ratio))
        for g in np.unique(b.batch):
            idx = b.batch == g
            np.testing.assert_array_equal(
                np.sort(b.nearby[idx]), np.sort(self.a.nearby[idx])
            )

    def test_tied_risk(self):
        h = RiskSets(self.a, self.ct)
        self.assertEqual(len(h.event), 18)
        self.assertEqual(h.risk[1].sum(), 4)
        zero, p = h.terms(np.zeros(len(self.a.time)))
        np.testing.assert_allclose(zero, 0)
        np.testing.assert_allclose(p.sum(1), 1)

    def test_cox_offset_invariance(self):
        h = RiskSets(self.a, self.ct)
        a = h.terms(self.a.nearby)
        b = h.terms(self.a.nearby + self.a.batch * 1e3)
        for u, v in zip(a, b, strict=True):
            np.testing.assert_allclose(u, v, atol=1e-9)

    def test_no_outcome_peek(self):
        mask = self.a.batch == 0
        counts = np.array([0, 1, 2, 0, 1, 1])
        h = RiskSets(self.a, self.ct)
        adjusted = replace(
            self.a,
            time=self.a.time + mask * 30,
            status=self.a.status * (~mask),
            ratio=self.a.ratio + mask * 1e8,
        )
        z = RiskSets(adjusted, self.ct)
        for key in h.design:
            np.testing.assert_allclose(
                h.fit(key, counts, 0.1)[1], z.fit(key, counts, 0.1)[1], atol=1e-10
            )

    def test_event_weights(self):
        h = RiskSets(self.a, self.ct)
        w = np.array([1, 2, 1, 0, 0, 1])
        x = h.score(w)
        y = h.score(3 * w)
        for k in h.design:
            self.assertAlmostEqual(x["event"][k], y["event"][k])
