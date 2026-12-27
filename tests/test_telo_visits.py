"""Synthetic stress tests for the two-channel forecast and source controls."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biotwinbench.simulators.telomere_tracking import PENALTIES
from biotwinbench.simulators.telomere_visits import (
    forecast,
    innovations,
    shrink,
    transitions,
    update,
)
from studies.telomere.mission.demo import HERE, render
from studies.telomere.mission.evaluate import RHO, errors, swaps
from studies.telomere.mission.match import compare
from studies.telomere.mission.sources import extract, load


class Mission(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(101)
        self.x = rng.normal(size=(6, 5, 2))
        self.ref = rng.normal(size=self.x.shape)
        self.x[3, 3, 1] = np.nan
        self.x[4, [1, 4]] = np.nan
        self.x[5, 1:] = np.nan

    def test_counts(self):
        for k, expected in enumerate([[4, 4, 5, 3], [4, 4, 4, 3]]):
            p = transitions(self.x, self.ref, k)
            np.testing.assert_array_equal(np.bincount(p.step), expected)
            self.assertEqual(len(np.unique(p.person)), 5)

    def test_no_bridging(self):
        p = transitions(self.x, self.ref)
        np.testing.assert_array_equal(p.step[p.person == 4], [2])
        np.testing.assert_allclose(
            p.history[p.person == 4, 2], np.mean(self.x[4, [0, 2], 0])
        )

    def test_no_hindsight(self):
        x = self.x.copy()
        x[0, 2:] += 50
        for make, model in [(transitions, forecast), (innovations, update)]:
            for target in [0, 1]:
                before = model(make(self.x, self.ref, target), 0, RHO)
                after = model(make(x, self.ref, target), 0, RHO)
                for k in before:
                    np.testing.assert_allclose(before[k][:2], after[k][:2], atol=1e-10)

    def test_held_labels_do_not_enter_fit(self):
        for make, model in [(transitions, forecast), (innovations, update)]:
            panel = make(self.x, self.ref)
            other = replace(
                panel, change=np.where(panel.person == 1, np.nan, panel.change)
            )
            before = model(panel, 1, RHO)
            after = model(other, 1, RHO)
            for k in before:
                np.testing.assert_array_equal(before[k], after[k])

    def test_zero_external_link(self):
        p = forecast(transitions(self.x, self.ref), 1, 0)
        np.testing.assert_array_equal(p["base"], p["linked"])
        est = update(innovations(self.x, self.ref), 1, 0)
        for a, b in [
            ("plus", "mean"),
            ("nuisance_plus", "nuisance"),
            ("own_plus", "own"),
        ]:
            np.testing.assert_array_equal(est[a], est[b])

    def test_constant_source(self):
        self.x[:, :, 1] = 1
        p = forecast(transitions(self.x, self.ref), 0, RHO)
        np.testing.assert_allclose(p["linked"], p["base"])

    def test_reference_offset(self):
        for make, model in [(transitions, forecast), (innovations, update)]:
            a = model(make(self.x, self.ref), 3, RHO)
            b = model(make(self.x + [10, -3], self.ref + 5), 3, RHO)
            for k in a:
                np.testing.assert_allclose(a[k], b[k], atol=1e-9)

    def test_baseline(self):
        p = innovations(self.x, self.ref)
        for k, v in update(p, 0, RHO).items():
            self.assertEqual(v[0], 0, k)
        a = p.change[0]
        self.assertAlmostEqual(a, self.x[0, 1, 0] - self.x[0, 0, 0])

    def test_shrinkage(self):
        x = np.array([[1.0], [-2], [4]])
        y = x[:, 0] * 2
        np.testing.assert_allclose(shrink(x, y, x), y[:, None] / (1 + PENALTIES))
        np.testing.assert_array_equal(
            shrink(x * 0, y, x), np.zeros((3, len(PENALTIES)))
        )

    def test_permutation_coverage(self):
        self.assertEqual(swaps(transitions(self.x, self.ref))["assignments"], 24)
        for k, n in enumerate([8, 10]):
            result = compare(self.x, self.ref, k)
            self.assertEqual(result["transitions"], n)
            self.assertTrue(1 <= result["at_least_as_good"] <= 24)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            transitions(self.x[:, :3], self.ref)
        with self.assertRaises(ValueError):
            transitions(self.x * np.nan, self.ref)
        for make, model in [(transitions, forecast), (innovations, update)]:
            p = make(self.x, self.ref)
            with self.assertRaises(ValueError):
                model(p, 0, 2)
            with self.assertRaises(ValueError):
                model(p, 5, RHO)

    def test_averaging(self):
        p = transitions(self.x, self.ref)
        loss = errors(p)["repeat"]
        self.assertEqual(loss.shape, (5, 3))
        for i, s in enumerate(loss):
            self.assertAlmostEqual(s[0], np.mean(p.change[p.person == i] ** 2))

    def test_digest_and_range(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "mission-cfRTL.csv").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load(folder)
        with patch("studies.telomere.mission.sources.urlopen") as fake:
            f = fake.return_value.__enter__.return_value
            f.status = 200
            with self.assertRaises(ValueError):
                extract()
            f.read.assert_not_called()

    def test_results(self):
        self.assertEqual((HERE / "demo.html").read_text(), render())
        d = json.loads((HERE / "results.json").read_text())
        self.assertFalse(d["connection"])
        self.assertFalse(d["superiority"])
        self.assertEqual(d["genomic"]["resamples"], 3125)
        self.assertEqual(d["cell_free"]["transitions"], 15)
