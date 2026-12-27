"""Tests on invented observations only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from biotwinbench.simulators import telomere_contrast as m
from studies.telomere.contrast import novel, sources


def fixture():
    rng = np.random.default_rng(913)
    n = 80
    x = rng.normal(size=(n, 8))
    x[:, 3] = rng.uniform(0.3, 0.95, n)
    x[:, 4] = 2.0
    x[1, 0] = np.nan
    host = rng.normal(8, 0.5, n)
    t = np.arange(n) % 20 + 1
    return {
        "basic": x,
        "signature": rng.normal(size=(n, 9)),
        "flags": rng.normal(size=(n, 2)),
        "stage": rng.normal(size=(n, 2)),
        "project": np.repeat(["a", "b", "c", "d"], 20),
        "hist": np.repeat(["X", "Y"], 40),
        "side": np.tile(np.repeat([0, 1], 20), 2),
        "host": host,
        "tumor": host + rng.normal(0, 0.1, n),
        "event": (t <= 14).astype(int),
        "time": t,
        "alt": t,
    }


class Checks(unittest.TestCase):
    def setUp(self):
        self.d = fixture()
        self.test = self.d["side"] == 1

    def test_outcomes_never_set_assay_forecast(self):
        x = self.d
        y = dict(x, tumor=x["tumor"] + 100 * self.test)
        a = m.Content(x, 1)
        b = m.Content(y, 1)
        p = a.predict()
        q = b.predict()
        for k in p:
            np.testing.assert_array_equal(p[k], q[k])
        w = m.weights(a.train, len(x["side"]))
        for shared in (False, True):
            np.testing.assert_array_equal(
                m.mixture(x, w, shared), m.mixture(y, w, shared)
            )

    def test_bootstrap_weights(self):
        d = m.Content(self.d, 1)
        for rng in (None, np.random.default_rng(42)):
            w = m.weights(d.train, 80, rng)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertTrue(np.all(w[self.test] == 0))
            for s in d.train.values():
                self.assertAlmostEqual(w[s].sum(), 0.5)

    def test_host_swap_hits_matched_only(self):
        a = m.Content(self.d, 1).predict()
        h = self.d["host"].copy()
        h[self.test] = h[self.test][::-1]
        b = m.Content(dict(self.d, host=h), 1).predict()
        np.testing.assert_array_equal(a["context"], b["context"])
        self.assertGreater(np.linalg.norm(a["matched"] - b["matched"]), 0.1)

    def test_shift_forgiven_only_by_centered(self):
        m1 = m.Content(self.d, 1)
        e = m1.errors({"x": self.d["tumor"] + 5})
        for center, raw in e.values():
            self.assertAlmostEqual(center[0], 0.0)
            self.assertAlmostEqual(raw[0], 25.0)

    def test_exclusion(self):
        self.d["side"][0] = 1
        with self.assertRaises(ValueError):
            m.Content(self.d, 1)

    def test_ordering_no_future_features(self):
        a = m.Ordering(self.d, 1).fit()[0]
        q = self.d["time"].copy()
        q[self.test] = q[self.test][::-1]
        b = m.Ordering(dict(self.d, time=q), 1).fit()[0]
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_censoring_ties(self):
        v = {"time": np.array([1, 2, 2, 3]), "event": np.array([0, 1, 0, 1])}
        a, b = m.pairs(v, np.arange(4), "time")
        self.assertEqual(list(zip(a, b, strict=True)), [(1, 3)])
        self.assertEqual(m.score(np.zeros(4), (a, b, np.ones(1)))[1], 0.5)

    def test_no_pairs(self):
        with self.assertRaises(ValueError):
            m.pairweight(
                {"x": (np.array([0]), np.array([2]))}, np.array([1.0, 1.0, 0.0])
            )

    def test_mixture_limit(self):
        self.d["basic"][:, 3] = 1.0
        w = m.weights(m.Content(self.d, 1).train, 80)
        p = m.mixture(self.d, w)
        np.testing.assert_allclose(
            p, m.Content(self.d, 1).predict()["context"], atol=1e-6
        )
        self.d["basic"][3, 3] = 1.02
        with self.assertRaises(ValueError):
            m.mixture(self.d, w)

    def test_novel_does_not_use_test_data(self):
        d = self.d
        d["side"][self.test] = 2
        d["hist"][self.test] = "Z"
        d, train, _ = novel.split(d, 2)
        w = m.weights(train, len(d["host"]))
        for k, p in novel.predictors(d, w).items():
            np.testing.assert_array_equal(
                p, novel.predictors(dict(d, tumor=d["tumor"] - self.test), w)[k]
            )

    def test_ambiguous_keys(self):
        with TemporaryDirectory() as f:
            a = Path(f) / "test"
            a.write_text("id\ttype\nA\tPrimary\nA\tOther\n")
            for spec in (True, False):
                with self.assertRaises(ValueError):
                    sources.table(a, spec)
            a.rename(Path(f) / sources.FILES["assay"][0])
            with self.assertRaises(ValueError):
                sources.fetch(f)

    def test_stage(self):
        self.assertEqual(sources.stage("IIA")[0], 2.0)
        self.assertEqual(sources.stage("unknown")[-1], 1.0)
        self.assertEqual(sources.stage("T3N1MX")[:3], [3.0, 1.0, 0.0])
