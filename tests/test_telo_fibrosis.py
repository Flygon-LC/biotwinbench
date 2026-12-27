import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_fibrosis as m
from studies.telomere.fibrosis import (
    audit,
    direction,
    evaluate,
    holdout,
    replication,
    sources,
)


class Tests(unittest.TestCase):
    def test_chain(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.gz"
            p.write_bytes(
                gzip.compress(
                    b"chain 1 chr1 200 + 20 35 chr1 200 + 65 84 1\n5 3 7\n7\n\nchain 1 chr2 200 + 20 35 chr2 200 - 65 80 2\n15\n"
                )
            )
            self.assertEqual(
                holdout.lift(
                    p, [(1, 21), (1, 25), (1, 26), (1, 29), (2, 21), (1, 35), (1, 36)]
                ),
                {(1, 21): 66, (1, 25): 70, (1, 29): 78, (1, 35): 84},
            )

    def test_alleles(self):
        r = [None, 1, 1, "rs1", "G", "A", None, None, 0.35, None, 0.2, 0.1]
        site = [1, 1, "G", "A", 1, 0.3, 0.65]
        self.assertEqual(sources.align(r, [site]), [-1, 0.3, 0.35])
        self.assertEqual(sources.align(r, [site, site]), "multiple")
        self.assertEqual(
            sources.align(r, [[1, 1, "T", "C", 1, 0.3, 0.35]]), "no_allele_match"
        )
        self.assertEqual(
            sources.align(r, [[1, 1, "G", "A", 1, 0.3, 0.35]]),
            "lung_frequency_or_invalid",
        )
        self.assertEqual(sources.alt(r, {"1:1:A:G": [0.65, 0.5, 0.1]}), -0.5)

    def test_exclusion(self):
        d = replication.pair(False)
        before = m.replication(*d[:8])
        keep = d[5] == 3
        d[3][keep] += 10
        after = m.replication(*d[:8])
        for k in before:
            np.testing.assert_array_equal(before[k][keep], after[k][keep])
        panel = evaluate.matrix("susceptibility", "combined")
        before = evaluate.fit(panel)[0]
        keep = panel[4] == 3
        panel[2][keep] *= 100.0
        after = evaluate.fit(panel)[0]
        for k in before:
            np.testing.assert_array_equal(before[k][keep], after[k][keep])

    def test_fixed_no_recalibration(self):
        d = replication.pair(False)
        k = [d[i] for i in [0, 1, 2, 3, 4, 6, 7]]
        v = [d[i] for i in [0, 1, 2, 6, 7]]
        x = m.external(k, v)
        b = m.external(k, [a[:1] for a in v])
        for name in x:
            self.assertAlmostEqual(x[name][0], b[name][0])

    def test_analytical(self):
        r = np.random.default_rng(13)
        x = r.normal(size=45)
        c = np.repeat(np.arange(9), 5)
        z = np.zeros(len(c), bool)
        bg = r.normal(size=(45, 4))
        se = r.uniform(0.1, 1, len(c))
        pred, slopes = m.project(x, x * 3, se, c, z, bg)
        np.testing.assert_allclose(pred["response"], 3 * x)
        np.testing.assert_allclose(list(slopes.values()), 3)
        np.testing.assert_allclose(pred["known"], 0)
        with self.assertRaises(ValueError):
            m.project(x, x * 3, se * 0, c, z, bg)

    def test_batched_null(self):
        d = replication.pair(False)
        joint = m.replication(*d[:8])["joint"]
        _, loss = m.conditional_shuffle(
            d[0], d[1], d[3], d[4], d[5], np.random.default_rng(9), 8
        )
        self.assertAlmostEqual(loss, (((joint - d[3]) / d[4]) ** 2).sum())
        signs = np.where(np.arange(len(joint)) % 2, -1, 1)
        dd = [v * signs if i in (0, 1, 3) else v for i, v in enumerate(d)]
        np.testing.assert_allclose(m.replication(*dd[:8])["joint"], joint * signs)

    def test_target_labels(self):
        for reverse, label in [(False, "clinical"), (True, "ehr")]:
            out = holdout.study(reverse)
            table = audit.read("fresh_" + label)["aligned"]
            self.assertEqual(len(table), 119)
            self.assertEqual(out["n"], 119)
            self.assertAlmostEqual(
                np.mean([(v[0] / v[1]) ** 2 for v in table.values()]),
                out["mse"]["zero"],
                6,
            )
            audit.audit(not reverse)

    def test_screen(self):
        self.assertEqual(len(direction.panel()), 250)
        prior = (
            sources.candidates()[1] + holdout.panel() + replication.selection.panel()
        )
        for r in direction.panel():
            self.assertTrue(r[12] >= 3.5)
            self.assertFalse(
                any(r[1] == s[1] and abs(r[2] - s[2]) <= 1000000 for s in prior)
            )
            prior.append(r)

    def test_joins(self):
        for name in evaluate.TRAITS:
            r = audit.read(name)
            self.assertEqual(len(r["aligned"]) + sum(r["excluded"].values()), 183)
            self.assertEqual(r["source"], evaluate.TRAITS[name])
        self.assertEqual(len(replication.pair(False)[0]), 126)
        self.assertEqual(len(replication.pair(True)[0]), 60)

    def test_gates(self):
        r = audit.read("susceptibility_results")
        self.assertFalse(r["passes"])
        self.assertFalse(r["checks"]["paired"])
        self.assertLess(r["combined"]["paired"]["response:known"][0], 0)
        for name in ["fvc", "dlco", "survival"]:
            self.assertFalse(audit.read(name + "_results")["passes"])

    def test_direction_independent(self):
        # Verify the sign tally without using the simulation or its allele transform.
        rows = audit.read("screen")["markers"]
        clinical = audit.read("screen_clinical")["aligned"]
        ehr = audit.read("screen_ehr")["aligned"]
        both = set(rows) & set(clinical) & set(ehr)
        for label, observed in [("clinical", clinical), ("ehr", ehr)]:
            score = direction.study(label == "clinical")
            self.assertEqual(score["n"], len(both))
            self.assertEqual(
                score["correct"]["blood"],
                sum(rows[k][1] * observed[k][0] < 0 for k in both),
            )
            self.assertEqual(
                score["correct"]["source"],
                sum(ehr[k][0] * clinical[k][0] > 0 for k in both),
            )
            self.assertFalse(score["passed"])

    def test_tiny_control(self):
        for name in ("replication", "usa_results"):
            r = audit.read(name)
            self.assertFalse(r["fixed"]["passed"])
            self.assertFalse(r["refit"]["passed"])
            for key in ("clinical", "ehr"):
                v = r[key]
                self.assertAlmostEqual(
                    v["gain"]["lung"],
                    100 * (1 - v["mse"]["joint"] / v["mse"]["lung"]),
                    4,
                )
