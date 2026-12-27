"""Invariance, archive consistency and held-out prediction, without participant files."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("numpy"):
    import numpy as np

    from biotwinbench.simulators import tissue_telomeres as tt
    from studies.telomere.tissues import (
        colonies,
        demo,
        evaluate,
        internal,
        moments,
        sources,
    )


@unittest.skipUnless(find_spec("numpy"), "Needs science extra")
class TissueChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(471)

        def person(i):
            z = rng.normal()
            return tt.Donor(
                2 + i % 6,
                1 + i % 2,
                str(i % 5),
                {k: (k + str(i % 3), float(z + rng.normal())) for k in tt.SITES},
            )

        cls.people = [person(i) for i in range(70)]
        cls.fit = tt.TissueModel.fit(cls.people, [i % 5 for i in range(70)])
        cls.person = person(71)

    def test_weight_matches_joint_solution(self):
        for n in (2, 3, 5):
            r = 0.23
            mat = (1 - r) * np.eye(n) + r
            np.testing.assert_allclose(
                np.linalg.solve(mat, np.full(n, r)), tt.source_weight(mat)
            )
        self.assertEqual(tt.source_weight(np.eye(3)), 0.0)
        with self.assertRaises(ValueError):
            tt.source_weight([[1, 2], [2, 1]])

    def test_target_is_actually_hidden(self):
        from dataclasses import replace

        p = self.person
        c = self.fit.calibration
        for k in tt.TARGETS:
            changed = replace(
                p, readings={**p.readings, k: (p.readings[k][0], float("nan"))}
            )
            self.assertEqual(self.fit.predict(p, k), self.fit.predict(changed, k))
            self.assertEqual(
                tt.internal_signal(c, p, k, 0.2), tt.internal_signal(c, changed, k, 0.2)
            )
            self.assertEqual(
                internal.features(internal.Panel(), c, p, k),
                internal.features(internal.Panel(), c, changed, k),
            )

    def test_same_container_never_used(self):
        p = tt.Donor(
            4,
            1,
            "",
            {
                "colon": ("a", 1.0),
                "pancreas": ("a", 4.0),
                "stomach": ("b", 2.0),
                "esophagus": ("b", 8.0),
                "lung": ("c", 3.0),
                "leg": ("a", 8.0),
                "blood": ("d", 3.0),
            },
        )
        self.assertEqual(tt.sources_for(p, "colon"), ("lung", "esophagus"))
        self.assertFalse(p.eligible("colon"))
        self.assertTrue(p.eligible("stomach"))

    def test_source_effect(self):
        c = self.fit.calibration
        d = self.person
        k = "colon"
        self.assertEqual(tt.internal_signal(c, d, k, 0), c.baseline(d, k))
        self.assertNotEqual(tt.internal_signal(c, d, k, 0.2), c.baseline(d, k))

    def test_unknown_plate_is_neutral(self):
        d = tt.Donor(4, 1, "", {"colon": ("new", 0.0)})
        c = self.fit.calibration
        self.assertAlmostEqual(
            tt.features(d) @ c.effects["colon"], c.baseline(d, "colon")
        )

    def test_corrupt_sources_rejected(self):
        with TemporaryDirectory() as root:
            (Path(root) / "tissues.csv").write_text("broken")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                sources.load(root)

    def test_resampling_is_paired(self):
        err = np.ones((40, 2, 2))
        err[:, :, 1] = np.arange(40)[:, None]
        n, counts, _, ratios = evaluate.estimates(err)
        self.assertEqual(n, 40)
        self.assertEqual(list(counts), [40, 40])
        np.testing.assert_array_equal(ratios[:, 0], ratios[:, 1])

    def test_moment_loss(self):
        x = np.arange(60, dtype=float).reshape(-1, 3) + 1
        m = x.T @ x / len(x)
        w = np.linalg.solve(m[:2, :2] + np.diag(np.diag(m[:2, :2])) * 0.1, m[:2, 2])
        self.assertAlmostEqual(
            colonies.loss(m, m, [0, 1], 2), np.mean((x[:, :2] @ w - x[:, 2]) ** 2)
        )

    def test_plans_and_decisions(self):
        for doc, archive in [
            ("PLAN", "results"),
            ("INTERNAL", "internal"),
            ("TRANSFER", "transfer"),
            ("COLONIES", "colonies"),
        ]:
            r = demo.read(archive)
            self.assertEqual(
                r["plan"],
                hashlib.sha256((demo.HERE / (doc + ".md")).read_bytes()).hexdigest(),
            )
            self.assertNotIn("GTEX-", json.dumps(r))
        self.assertFalse(demo.read("results")["pair_passed"])
        self.assertTrue(demo.read("internal")["shared_passed"])
        self.assertTrue(demo.read("transfer")["shared_passed"])

    def test_shared_replay_and_overlap(self):
        a = demo.read("internal")["main"]
        t = demo.read("transfer")
        self.assertEqual(a["swaps"], t["original"]["swaps"])
        self.assertEqual(a["rho"], t["additional"]["rho"])
        self.assertEqual(
            t["additional"]["donors"] - t["overlap"], t["disjoint"]["donors"]
        )
        for k, v in a["gain_over"].items():
            self.assertEqual(t["original"]["gain_over"][k], v)
        self.assertLess(t["disjoint"]["gain_over"]["nuisance"][1], 0)
        self.assertLess(t["additional"]["gain_over"]["pooled"][0], 0)

    def test_published_pearson_conversion(self):
        m = moments.matrix(moments.R2, age=False)
        self.assertAlmostEqual(m[0, 1] ** 2, 0.71)
        self.assertGreater(m[0, 1], 0.8)
        self.assertGreater(np.linalg.eigvalsh(moments.matrix(moments.R2)).min(), 0.0)

    def test_change_identity_and_no_signal(self):
        from studies.telomere.tissues.lymphocytes import replay

        r = replay(4, [0.0] * 10, 0.2)
        self.assertAlmostEqual(r["normalized_mse"]["average"], 1 + 1 / 3)
        self.assertGreater(r["normalized_mse"]["baseline_sources"], 1)

    def test_unpaired_predictions_rejected(self):
        err = np.ones((40, 2, 2))
        err[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            evaluate.estimates(err)

    def test_demo_offline(self):
        self.assertEqual((demo.HERE / "demo.html").read_text(), demo.build())
        self.assertNotIn("GTEX-", demo.build())
        self.assertNotIn("<script", demo.build())
