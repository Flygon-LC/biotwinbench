"""Check cross-tissue and copy-specific estimators without study records."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose

from biotwinbench.simulators import telomere_matched as sim
from studies.telomere.matched import demo, study, third


class Matched(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(339)
        self.x, self.y = self.rng.normal(size=(2, 8, 6))
        self.mask = self.rng.random((8, 6)) > 0.2
        self.mask[:, :2] = True
        self.n = self.rng.integers(5, 25, size=(8, 6))
        self.g = np.repeat(np.arange(4), 2)

    def test_center(self):
        z = sim.center(self.x, self.mask)
        assert_allclose(z.sum(1), 0, atol=1e-13)
        assert_allclose(z[~self.mask], 0)
        with self.assertRaises(ValueError):
            sim.center(self.x, self.mask & False)

    def test_map_omits_target(self):
        base, dx = sim.deviations(self.x, self.y, self.n, self.mask)
        for i in range(len(self.x)):
            other = np.delete(sim.center(self.y, self.mask), i, axis=0)
            m = np.delete(self.mask, i, axis=0)
            expected = sim.center(other.sum(0) / m.sum(0).clip(min=1), self.mask[i])
            assert_allclose(expected, base[i], atol=1e-13)
        assert_allclose(dx.sum(1), 0, atol=1e-12)

    def test_no_access_to_predicted_person(self):
        for fn in (
            lambda *p: sim.predict(p, ["1p", "1q", "2p", "2q", "3p", "3q"], 0.6),
            sim.refit,
        ):
            a = fn(self.x, self.y, self.n, self.mask)
            y = self.y.copy()
            y[3] += self.rng.normal(size=6) * 100
            b = fn(self.x, y, self.n, self.mask)
            for k in a:
                assert_allclose(a[k][3], b[k][3], atol=1e-10)

    def test_direction_matches_manual(self):
        m = sim.alignment(self.x, self.y, self.n, self.mask)
        d = sim.center(self.y - self.x, self.mask)
        for j, row in enumerate(m):
            den = np.delete(self.mask, j, axis=0).sum(0).clip(min=1)
            self.assertAlmostEqual(
                row.sum(),
                d[j] @ (np.delete(d, j, axis=0).sum(0) / den) / self.mask[j].sum(),
            )
        assert_allclose(np.diag(m), 0)

    def test_nested_chromosomes(self):
        z = self.rng.normal(size=(8, 3))
        a = sim.nested(z, self.y, self.g)
        b = sim.contrast_predict(z, self.y[:, 0], self.g)
        self.y[:2] += 1e3
        assert_allclose(sim.nested(z, self.y, self.g)[:2], a[:2])
        for k, v in sim.contrast_predict(z, self.y[:, 0], self.g).items():
            assert_allclose(v[:2], b[k][:2])

    def test_shape_no_peeking(self):
        z = self.rng.normal(size=(8, 2, 3))
        x, y = self.rng.normal(size=(2, 8, 2, 5))
        a = sim.shape_predict(z, x, y, self.g)
        y[:2] += 100
        for k, v in sim.shape_predict(z, x, y, self.g).items():
            assert_allclose(v[:2], a[k][:2])

    def test_ratio_error_identity(self):
        x = self.rng.normal(size=(20, 2))
        y = self.rng.normal(size=(20, 2))
        actual = np.mean(((x - x.mean()) - (y - y.mean())) ** 2)
        mid = (x - y).mean(1)
        self.assertAlmostEqual(
            actual, mid.var() + np.mean(np.diff(x - y, axis=1) ** 2) / 4
        )

    def test_inputs_pinned(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p / "sanchez.zip").write_bytes(b"broken")
            (p / "karimian-v2.pdf").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                study.load(p, False)
            with self.assertRaises(ValueError):
                third.pixels(p, False)

    def test_figure_arms(self):
        self.assertEqual(len(third.BOTH), 31)
        i = [j for k in third.BOTH.values() for j in [k, k + 1]]
        self.assertEqual(len(set(i)), 62)
        self.assertTrue(set(third.BOTH).issubset(study.LABELS))

    def test_figure_arithmetic(self):
        def read(name):
            return json.loads((study.HERE / (name + ".json")).read_text())

        pred, observed, ridge = np.array(read("compare")["points"]).T
        self.assertEqual(np.sum(pred * observed > 0), 26)
        self.assertEqual(np.sum(observed == 0), 1)
        self.assertEqual(np.argmax(abs(pred - observed)), 21)
        self.assertAlmostEqual(
            np.mean((pred - observed) ** 2) ** 0.5, read("third")["both"]["rmse"]
        )
        self.assertAlmostEqual(
            np.mean((ridge - observed) ** 2) ** 0.5, read("compare")["ridge"]["rmse"]
        )
        self.assertLess(read("compare")["ridge"]["bounds"][0], 0)
        self.assertLess(
            read("results")["primary"]["colon"]["matched"]["map"]["gain"], 0
        )

    def test_panel_discrepancies(self):
        record = json.loads((study.HERE / "panels.json").read_text())
        self.assertEqual(record["worst_b"], "16q")
        self.assertEqual(record["missing"], ["18p"])
        self.assertEqual(record["disagree"], ["3p", "19p"])
        self.assertEqual(record["tie_b"], ["2q"])
        self.assertTrue(
            record["both_robust"] <= record["both_correct"] <= record["paired"]
        )

    def test_page(self):
        html = demo.render()
        self.assertNotIn("%%", html)
        self.assertEqual(html, (study.HERE / "demo.html").read_text())
        self.assertEqual(html.count('<i class="dot'), 28)
