"""Synthetic invariants and public aggregate-only checks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim
from studies.telomere.clinical import evaluate, rna, sources


class AssayTests(unittest.TestCase):
    def test_numerical_ties(self):
        # A sub-ulp difference in a matrix product cannot break a clinical tie.
        y = np.array([1.0, 0.0, 0.0])
        p = np.array([0.3, np.nextafter(0.3, 1.0), 0.2])
        self.assertEqual(sim.measure(y, np.ones(3), p)["auc"], 0.75)

    def test_batch(self):
        z = np.array([0, 5, 1, 1, 4])
        np.testing.assert_allclose(sim.percentiles(z), [0.1, 0.9, 0.4, 0.4, 0.7])
        np.testing.assert_array_equal(sim.percentiles(np.exp(z)), sim.percentiles(z))
        with self.assertRaises(ValueError):
            sim.percentiles([1, np.nan])

    def test_time_and_censoring(self):
        d = [4, 5, 5, 7, 365.25, 465]
        y, w = sim.horizon(d, [0, 0, 1, 1, 0, 1], 1, True)
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 0, 0])
        np.testing.assert_allclose(w, [0, 0, 1.2, 1.5, 1.5, 1.5])
        for values in ([-1, 2], [1, np.nan]):
            with self.assertRaises(ValueError):
                sim.horizon(values, [1, 0], 2)

    def test_auc_and_scores(self):
        y = np.array([1, 1, 0, 0])
        w = np.array([1, 1, 2, 1])
        p = np.array([0.5, 1.0, 0.5, 0])
        result = sim.measure(y, w, p)
        self.assertAlmostEqual(result["auc"], 5 / 6)
        self.assertAlmostEqual(result["brier"], 0.15)
        self.assertAlmostEqual(result["gap"], -0.1)
        self.assertEqual(sim.paired(y, w, p, p), {"gain": 0, "range": [0, 0]})

    def test_fit(self):
        rng = np.random.default_rng(30)
        x = rng.normal(size=(58, 4))
        x[:, 0] = 1.0
        y = rng.integers(2, size=len(x))
        w = rng.uniform(0.5, 2, size=len(y))
        m = sim.fit(x, y, w)
        error = (m.probability(x) - y) * w / w.sum()
        self.assertAlmostEqual(error.sum(), 0.0, places=8)
        np.testing.assert_allclose(
            ((x - m.center) / m.scale).T @ error, -0.05 * m.coef[1:], atol=1e-8
        )
        np.testing.assert_allclose(
            m.probability(x), sim.fit(x * 3 - 1, y, w).probability(x * 3 - 1)
        )
        with self.assertRaises(ValueError):
            sim.fit(x, y * 0, w)

    def test_shuffle(self):
        x = np.array([[0, 1], [0, 1], [1, 2], [1, 2]], float)
        y = np.array([0.0, 0.0, 1.0, 1.0])
        w = np.ones(4)
        r = sim.reassign(sim.fit(x, y, w), x, 1, y, y, w)
        self.assertEqual(r["tail"], 1.0)

    def test_anchor(self):
        c = np.zeros((5, 7))
        c[:2, 4] = 1
        z = np.arange(5.0)
        q = sim.anchor_features(c, z, "mycn")
        np.testing.assert_array_equal(q[:, 7], z - 0.5)
        np.testing.assert_array_equal(q, sim.anchor_features(c, z - 5, "mycn"))
        with self.assertRaises(ValueError):
            sim.anchor_features(c * 0, z, "mycn")

    def test_hiding_labels(self):
        rng = np.random.default_rng(191)
        sample = rng.integers(2, size=(60, 16)).astype(float)
        sample[:, 7] = rng.normal(size=60)
        sample[:, 12] = sample[:, 14] = rng.integers(2000, 3000, size=60)
        alt = sample.copy()
        alt[:, 8] = 1 - alt[:, 8]
        # Assay labels never enter the selected assay design.
        x, y, w = evaluate.prepare(sample, "assay", 0, "main")
        z, _, _ = evaluate.prepare(alt, "assay", 0, "main")
        np.testing.assert_array_equal(x, z)
        for test in (alt, sample):
            test[:, 12:] = rng.integers(1, 3, size=(60, 4))
            xx, yy, ww = evaluate.prepare(test, "assay", 0, "main")
            np.testing.assert_array_equal(x[:, :10], xx[:, :10])
            np.testing.assert_array_equal(ww, w)
            self.assertEqual(yy.shape, y.shape)

    def test_controls_selected_on_training(self):
        table = {"NM_" + str(i): np.arange(15) * (i % 3 + 1) + i for i in range(300)}
        table[rna.TERT] = np.arange(15)
        group = np.arange(10)
        match = rna.matched(table, group)
        for i, v in enumerate(table.values()):
            v[10:] *= i
        self.assertEqual(rna.matched(table, group), match)
        self.assertNotIn(rna.TERT, match)
        self.assertEqual(len(match), 250)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tmp"
            path.write_bytes(b"x")
            with self.assertRaises(ValueError):
                sources.verify(path, "", "1234", False)

    def test_landmark_has_no_future_information(self):
        dates = np.array(
            [
                [400, 1, 100, 1],
                [1099, 1, 1099, 1],
                [2400, 1, 1060, 1],
                [1450, 0, 799, 0],
                [1400, 0, 1360, 0],
            ],
            float,
        )
        mask, before = sim.landmark(dates, 3)
        np.testing.assert_array_equal(mask, [0, 1, 1, 0, 1])
        np.testing.assert_array_equal(before[:, 0], [0, 1, 0])
        dates[1] = [4500, 0, 3300, 1]
        dates[4] = [1500, 1, 1200, 1]
        same, after = sim.landmark(dates, 3)
        np.testing.assert_array_equal(same, mask)
        np.testing.assert_array_equal(after, before)

    def test_release(self):
        def read(k):
            return json.loads((evaluate.HERE / f"{k}.json").read_text())

        first, r, expr = map(read, ["results", "relapse", "rna"])
        self.assertEqual(first["assay0"]["main"]["test"], 117)
        self.assertTrue(first["assay0"]["met"])
        self.assertFalse(first["death5"]["met"])
        self.assertFalse(expr["specificity"])
        self.assertEqual(r["main"]["test"], 39)
        self.assertLess(r["rna_cog"]["base"]["range"][0], 0)
        for k in ["diagnosis", "reverse", "main"]:
            self.assertAlmostEqual(
                r[k]["refit"]["base"]["gain"], r[k]["comparison"]["gain"]
            )

    def test_two_routes(self):
        from studies.telomere.clinical import overlap, routes

        a = np.random.default_rng(923).normal(size=(20, 9))
        a[:, 0] = np.abs(a[:, 0])
        a[:, 7:] = [2200, 0]
        a[0, 7:] = [-1, 1]
        d, y = routes.make(a, 5)
        self.assertEqual(len(y), 19)
        np.testing.assert_allclose(
            d["routes"][:, -1], 1 - (1 - d["content"][:, -1]) * (1 - d["rna"][:, -1])
        )
        a[1:, 7:] = [1000, 1]
        changed, v = routes.make(a, 5)
        self.assertEqual(sum(v), 19)
        for k in d:
            np.testing.assert_array_equal(d[k], changed[k])
        _, q, w = overlap.matrices(a, np.arange(20) < 5)
        self.assertEqual(len(w), 4)
        np.testing.assert_array_equal(q, d["rna"][:4, -1])
        with self.assertRaises(ValueError):
            sim.route_features(a, a[:, 0], a[:-1, 1])

    def test_explorer(self):
        from studies.telomere.clinical import demo

        html = demo.render()
        self.assertNotIn("%%", html)
        self.assertNotIn("<script", html)
        self.assertEqual(html, (evaluate.HERE / "demo.html").read_text())

    def test_cutoff(self):
        late = json.loads((evaluate.HERE / "relapse.json").read_text())
        values = json.loads((evaluate.HERE / "cutoff.json").read_text())
        for name, group in [
            ("diagnosis", "diagnosis"),
            ("relapse", "main"),
            ("unpaired", "unpaired"),
        ]:
            test = late[group]
            self.assertAlmostEqual(
                values[name]["cutoff_minus_linked"],
                test["threshold"]["brier"] - test["scores"]["linked"]["brier"],
            )
            self.assertLess(values[name]["range"][0], 0)
            self.assertGreater(values[name]["range"][1], 0)
