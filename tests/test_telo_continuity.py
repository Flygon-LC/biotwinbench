"""Synthetic invariance tests and aggregate study checks. No patient inputs."""

import json
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_continuity as m
from studies.telomere.continuity import sources, transfer, view
from studies.telomere.continuity.replay import HERE


def report(name):
    return json.loads((HERE / f"{name}.json").read_text())


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(192)
        self.x = rng.normal(size=(40, 3))
        self.y = rng.normal(size=40)

    def test_group_deletion(self):
        groups = np.arange(40) // 2
        w = m.samples(20, 5, 42)
        pred = m.family_out(self.x, self.y, w, groups)
        for i, counts in enumerate(w):
            for k in range(20):
                ix = np.repeat(np.arange(40), counts[groups].astype(int))
                ix = ix[groups[ix] != k]
                d = m.design(self.x)
                beta = np.linalg.lstsq(d[ix], self.y[ix], rcond=None)[0]
                np.testing.assert_allclose(
                    pred[i, groups == k], d[groups == k] @ beta, atol=1.0e-10
                )

    def test_target_cannot_change_own_forecast(self):
        w = m.samples(40, 6, 42)
        first = m.leave_out(self.x, self.y, w)
        self.y[3] += 800
        np.testing.assert_allclose(
            first[:, 3], m.leave_out(self.x, self.y, w)[:, 3], atol=1.0e-10
        )

    def test_twin_cannot_change_siblings_forecast(self):
        w = m.samples(20, 3, 123)
        g = np.arange(40) // 2
        first = m.family_out(self.x, self.y, w, g)
        self.y[4] += 200
        np.testing.assert_allclose(
            first[:, 5], m.family_out(self.x, self.y, w, g)[:, 5], atol=1.0e-10
        )

    def test_batch_limits(self):
        a = self.x[:, 0]
        w = m.samples(40, 2, 513)
        r, p = m.from_history(np.column_stack([a, a]), w)
        np.testing.assert_allclose(r, 1)
        np.testing.assert_allclose(p["two"], np.tile(a, (3, 1)), atol=1.0e-12)
        r, p = m.from_history(np.column_stack([a, -a]), w)
        np.testing.assert_allclose(r, 0)
        np.testing.assert_allclose(p["two"], p["one"])

    def test_batch_cannot_read_third_wave(self):
        with self.assertRaises(ValueError):
            m.from_history(self.x, np.ones((1, 40)))
        with self.assertRaises(ValueError):
            m.from_history(np.ones((8, 2)), np.ones((1, 8)))

    def test_moment_update(self):
        x = self.x[:, :2].copy()
        x[:, 1] += 2 * x[:, 0]
        r, p = m.from_history(x, np.ones((1, len(x))))
        v = np.cov(x.T)
        rho = 2 * v[0, 1] / v.trace()
        mean = x[:, 1].mean()
        self.assertAlmostEqual(r[0, 0], rho)
        np.testing.assert_allclose(
            p["two"][0], mean + 2 * rho / (1 + rho) * (x.mean(1) - mean)
        )

    def test_logistic_no_test_label_or_scaling(self):
        y = self.y > 0
        train = np.arange(40) < 30
        w = m.samples(40, 3, 453)
        out = m.logistic_fit(self.x, y, train, ~train, w)
        y[~train] = ~y[~train]
        self.x[-1] += 1000
        updated = m.logistic_fit(self.x, y, train, ~train, w)
        np.testing.assert_allclose(out[:, :-1], updated[:, :-1], atol=1.0e-12)
        with self.assertRaises(ValueError):
            m.logistic_fit(self.x, y, train, train, w)

    def test_prevalence(self):
        y = self.y > 0
        train = np.arange(40) < 30
        w = m.samples(40, 10, 482)
        out = m.logistic_fit(self.x[:, :0], y, train, ~train, w)
        np.testing.assert_allclose(
            out[:, 0], (w[:, train] @ y[train]) / w[:, train].sum(1)
        )

    def test_matching_by_stratum(self):
        pair = transfer.pairs(
            np.array([0, 0.2, 0.22, 0.24, 0.26]), np.array([1, 1, 2, 2, 1])
        )
        np.testing.assert_array_equal(pair, [[1, 4], [2, 3]])

    def test_permutation_expectation(self):
        mat = np.arange(16).reshape(4, 4) ** 2
        scores = [np.mean(mat[np.arange(4), p]) for p in permutations(range(4))]
        self.assertAlmostEqual(transfer.expected(mat, np.zeros(4)), np.mean(scores))
        v = transfer.swaps(np.arange(4), mat, np.array([0, 0, 1, 1]))
        self.assertEqual(v["assignments"], 4)
        self.assertAlmostEqual(
            v["mean_loss"], transfer.expected(mat, np.array([0, 0, 1, 1]))
        )

    def test_download_fails_closed(self):
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / "nypum.pdf"
            bad.write_bytes(b"wrong file")
            with self.assertRaises(ValueError):
                sources.verify(t)
            bad.unlink()
            bad.symlink_to(Path(t) / "missing")
            with self.assertRaises(ValueError):
                sources.verify(t)

    def test_triples(self):
        d = report("joint")
        self.assertEqual(
            sum(
                d[k]["complete"]
                for k in ["swedish", "maternal", "prague", "bee", "satsa"]
            ),
            525,
        )
        self.assertEqual(report("third")["first"]["n"], 49)
        self.assertEqual(report("stress")["assays"]["satsa"]["families"], 216)
        for k in ["maternal", "swedish"]:
            first = report("results")[k]
            self.assertEqual(
                first["vs"]["latest"]["gain"], d[k]["pooled_vs_latest"]["gain"]
            )
            self.assertLess(first["vs"]["latest"]["interval"][0], 0)
        self.assertLess(d["satsa"]["history_vs_one"]["interval"][1], 0)

    def test_sparse_outcomes(self):
        d = report("results")["function"]
        self.assertEqual(d["missing_flag_no"], 6)
        self.assertEqual(d["flag"]["events"], d["observed"]["events"])
        self.assertEqual(d["flag"]["n"] - d["observed"]["n"], 6)
        self.assertLess(d["flag"]["interval"][0], 0)
        self.assertLess(d["motor"]["gain"], 0)

    def test_same_site(self):
        transfer = report("transfer")
        stress = report("stress")["function"]["shift"]
        joint = report("joint")["transfer"]
        self.assertEqual(
            (transfer["train"], transfer["n"], transfer["events"]), (118, 25, 5)
        )
        self.assertEqual(stress["gain"], transfer["gain"])
        self.assertEqual(transfer["pairs"]["as_good"], 131)
        self.assertEqual(
            transfer["pairs"]["assignments"], 2 ** transfer["pairs"]["pairs"]
        )
        self.assertEqual(transfer["completions"]["wins"], 30)
        self.assertEqual(transfer["discordant"], 5)
        self.assertLess(joint["source_prevalence"]["base"], stress["base"])
        self.assertLess(joint["source_prevalence"]["interval"][0], 0)
        self.assertEqual(joint["clinical"]["interval"], stress["interval"])

    def test_demo(self):
        view.check()
        page = view.build()
        self.assertNotIn("@@", page)
        for text in (
            "+16.7%",
            "+11.8%",
            "−87.6%",
            "131",
            "25.1%",
            "4.2%",
            "525",
            "UK study",
            "reduced-motion",
        ):
            self.assertIn(text, page)
