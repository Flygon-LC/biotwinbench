import gzip
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_panels as model
from studies.telomere.panels import evaluate, mask, pair, sources, verify


class TestPanels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(553)

    def test_day_boundary(self):
        d = np.array(
            [
                [3, 1, 0, days, event]
                for days, event in [
                    (1094, 0),
                    (1095, 0),
                    (1095, 1),
                    (1096, 1),
                    (2, 1),
                    (3, np.nan),
                ]
            ]
        )
        valid, known, y = model.labels(d)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(known, [0, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(y[known], [0, 1, 0, 1])
        d[2, 1] = np.nan
        self.assertFalse(model.labels(d)[1][2])

    def test_exact_unknown(self):
        y, p, q = self.rng.random((3, 8))
        y = (y > 0.4).astype(float)
        for n in [0, 3, 8]:
            known = np.arange(8) < n
            possibilities = []
            for a in itertools.product([0, 1], repeat=8 - n):
                t = y.copy()
                t[~known] = a
                possibilities.append(evaluate.score(q, t) - evaluate.score(p, t))
            np.testing.assert_allclose(
                model.unknown_bounds(y, p, q, known),
                [min(possibilities), max(possibilities)],
            )

    def test_irls(self):
        x = self.rng.normal(size=(40, 3))
        y = (self.rng.random(40) > 0.7).astype(float)
        x = np.c_[x, x[:, 2], np.zeros(40)]
        b = model.fit(x, y)
        err = model.predict(b, x) - y
        np.testing.assert_allclose(err @ x / 40 + 0.03 * b[1:] * x.var(0), 0, atol=1e-8)
        self.assertAlmostEqual(err.mean(), 0)
        self.assertAlmostEqual(b[3], b[4])
        for penalty in [0, np.inf]:
            with self.assertRaises(ValueError):
                model.fit(x, y, penalty)

    def test_not_using_test_labels(self):
        x = self.rng.normal(size=(100, 3))
        y = np.arange(100) % 2
        a = {"one": x[:80]}
        b = {"one": x[80:]}
        self.assertTrue(
            np.array_equal(
                evaluate.assess(a, y[:80], b, y[80:])[1]["one"],
                evaluate.assess(a, y[:80], b, 1 - y[80:])[1]["one"],
            )
        )

    def test_permutes_only_within_group(self):
        groups = np.arange(60) % 4
        idx = evaluate.shuffled(groups, self.rng)
        np.testing.assert_array_equal(groups[idx], groups)
        np.testing.assert_array_equal(np.sort(idx), np.arange(60))
        self.assertFalse(np.array_equal(idx, np.arange(60)))

    def test_rank_after_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "f.gz"
            with gzip.open(f, "wt") as out:
                out.write('"key"\t2\t4\t\t2\n')
            v = sources.expr(f, {"key": "A"}, 4, np.array([True, True, False, True]))[
                "A"
            ]
            np.testing.assert_allclose(v, np.array([-1, 2, -1]) / np.sqrt(2))
            with self.assertRaises(ValueError):
                sources.verify(tmp, files={"f.gz": ("", "invalid")})

    def test_masked_fits_direct(self):
        a, b, y, t = [
            self.rng.normal(size=(m, n))
            for m, n in [(20, 6), (14, 6), (20, 7), (14, 7)]
        ]
        a[:, 2] = 0
        for ix, (c, w) in enumerate(model.masked_system(a, y)):
            np.testing.assert_array_equal(np.diag(w[-7:]), 0)
            for j in range(7):
                use = [k for k in range(7) if j != k and (ix or (j < 4) == (k < 4))]
                ref = verify.residual(
                    np.c_[a, y[:, use]], y[:, j], np.c_[b, t[:, use]], t[:, j]
                )
                self.assertAlmostEqual(
                    ref, np.mean((np.c_[b, t] @ w[:, j] + c[j] - t[:, j]) ** 2)
                )

    def test_partner_cannot_see_target(self):
        a, b, y, t = [
            self.rng.normal(size=(m, n))
            for m, n in [(30, 6), (15, 6), (30, 2), (15, 2)]
        ]
        est = pair.joint(a, y, b, t)
        for j in (0, 1):
            fake = t.copy()
            fake[:, j] += 1e6
            np.testing.assert_array_equal(est[:, j], pair.joint(a, y, b, fake)[:, j])
        np.testing.assert_allclose(
            pair.compare(a, y, b, t), pair.stronger([a, a], y, [b, b], t)[0]
        )

    def test_frozen_plans(self):
        for file, h in {
            **evaluate.PLANS,
            "PAIR.md": pair.PLAN,
            "MASK.md": mask.PLAN,
        }.items():
            self.assertEqual(sources.digest(evaluate.ROOT / file), h)

    def test_signs_and_bounds(self):
        r = json.loads((evaluate.ROOT / "results.json").read_text())
        self.assertEqual(evaluate.gate(r), r["pass"])
        for k in ["rna_to_nrc", "nrc_to_rna"]:
            self.assertLess(r[k]["unknown"]["growth"][1], 0)
            self.assertLess(r[k]["gain_pct"]["linked_vs_growth"], 0)
            self.assertGreater(r[k]["bootstrap"]["linked_vs_growth"][1], 0)

    def test_arm_dual_vs_augmented_features(self):
        from studies.telomere.panels import arm

        x, z = self.rng.normal(size=(25, 12)), self.rng.normal(size=(15, 12))
        y = self.rng.normal(size=25)
        base = model.genome_kernel(x, z)
        local = model.genome_kernel(x[:, 2:4], z[:, 2:4])
        for penalty, weight in [(1, 0), (0.1, 1), (10, 10)]:
            a, b = [
                np.c_[v / np.sqrt(12), v[:, 2:4] * np.sqrt(weight / 2)] for v in [x, z]
            ]
            beta = np.linalg.solve(
                a.T @ a + penalty * np.eye(a.shape[1]), a.T @ (y - y.mean())
            )
            np.testing.assert_allclose(
                model.arm_fit(base, local, y, penalty, weight),
                b @ beta + y.mean(),
                atol=1e-11,
            )
        self.assertEqual(len(set(arm.PERMS)), 265)
        for p in arm.PERMS:
            self.assertTrue(all(i != j for i, j in enumerate(p)))

    def test_repeated_row_bootstrap(self):
        from studies.telomere.panels import arm

        x, z, y, t = [
            self.rng.normal(size=shape)
            for shape in [(24, 30), (12, 30), (24, 6), (12, 6)]
        ]
        arms = [np.arange(i, i + 3) for i in range(6)]
        u = self.rng.integers(len(x), size=len(x))
        base, (local, _) = arm.kernels(x, y, z, arms)
        cfg = {"mix": [(0.1, 1)] * 6, "all": [(1, 0)] * 6}
        fast = arm.resampled(base, local, y, t, cfg, u)
        ref, (blocks, _) = arm.kernels(x[u], y[u], z, arms)
        for out, name in zip(fast, ["mix", "all"], strict=True):
            p = np.column_stack(
                [
                    model.arm_fit(ref, k, y[u, j], *cfg[name][j])
                    for j, k in enumerate(blocks)
                ]
            )
            np.testing.assert_allclose(out, ((p - t) ** 2).mean(1), atol=1e-11)

    def test_random_panel_never_sees_itself(self):
        from studies.telomere.panels import sequence

        x, z, y, t = [
            self.rng.normal(size=shape)
            for shape in [(22, 36), (15, 36), (22, 6), (15, 6)]
        ]
        ix = [np.arange(j, j + 6) for j in range(0, 36, 6)]
        gain = sequence.other_panels(x, y, z, t, ix, 1)["median"]
        rng = np.random.default_rng(4660)
        v = [rng.choice(k) for k in ix]
        cols = np.setdiff1d(np.arange(36), v)
        base = model.genome_kernel(x[:, cols], z[:, cols])
        ref = model.arm_fit(base, base, x[:, v], 1.0, 0.0)
        p = []
        for j, i in enumerate(v):
            use = ix[j][ix[j] != i]
            local = model.genome_kernel(x[:, use], z[:, use])
            p.append(model.arm_fit(base, local, x[:, i], 1.0, 1.0))
        self.assertAlmostEqual(
            gain,
            evaluate.gain(
                np.mean((np.column_stack(p) - z[:, v]) ** 2),
                np.mean((ref - z[:, v]) ** 2),
            ),
        )

    def test_chromosome_archives(self):
        from studies.telomere.panels import arm, sequence

        for name, m in [("ARM", arm), ("SEQUENCE", sequence)]:
            self.assertEqual(sources.digest(evaluate.ROOT / (name + ".md")), m.PLAN)
        r = json.loads((evaluate.ROOT / "arm.json").read_text())
        for k in ("lung91", "lung60", "colon177", "normal65", "normal60"):
            self.assertEqual(r[k]["pass"], not k.startswith("normal"))
            q = r[k]["mse"]
            self.assertAlmostEqual(
                evaluate.gain(np.mean(q["mix"]), np.mean(q["all"])),
                r[k]["all"]["gain"],
                places=5,
            )

    def test_result_explorer(self):
        from studies.telomere.panels import view

        html = view.render()
        self.assertEqual(html, (evaluate.ROOT / "demo.html").read_text())
        self.assertNotIn("@@", html)
        self.assertEqual(html.count("<article>"), 4)
        self.assertNotIn("https:", html)

    def test_stronger_baseline(self):
        from studies.telomere.panels import colon, stress

        x, z = self.rng.normal(size=(33, 37)), self.rng.normal(size=(13, 37))
        y = self.rng.normal(size=(33, 6))
        ix = [np.arange(i, i + 5) for i in range(6)]
        b = stress.features(x, y, z, ix)
        pred = stress.fit3(b, y, 0, (0, 1.0, 1.0), 0.1)
        expected = colon.plus(colon.plus(b[0], b[1][0][0], 1.0), b[1][0][2], 0.1)
        err = colon.error(expected, y[:, 0], np.zeros(len(z)), np.arange(len(x)), 1.0)
        np.testing.assert_allclose(pred**2, err, atol=1e-11)

    def test_overlap_display(self):
        from studies.telomere.panels import colon, stress, tissue

        html = (evaluate.ROOT / "demo.html").read_text()
        for name, m in [("STRESS", stress), ("COLON", colon), ("TISSUE", tissue)]:
            self.assertEqual(sources.digest(evaluate.ROOT / (name + ".md")), m.PLAN)
        self.assertNotIn("GSE14333", html)
        q = json.loads((evaluate.ROOT / "colon.json").read_text())
        t = json.loads((evaluate.ROOT / "tissue.json").read_text())
        studies = [q["GSE33113"], q["GSE37892"], t["microdissected"]]
        self.assertEqual(sum(d["n"] for d in studies), 324)
        for d in studies:
            self.assertTrue(d["pass"])
            self.assertEqual(d["swaps"]["ge"], 0)
            self.assertGreater(d["refits"][0], 0)
            self.assertIn(f"{d['increment']['gain']:.2f}%", html)
            m = d["mse"]
            self.assertAlmostEqual(
                evaluate.gain(np.mean(m["added"]), np.mean(m["rich"])),
                d["increment"]["gain"],
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
