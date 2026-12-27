"""Synthetic checks and archived aggregate regressions. No cohort downloads."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biotwinbench.simulators import telomere_rearrangement as m
from studies.telomere.rearrangement import (
    audit,
    demo,
    match,
    robust,
    sources,
    survival,
    transfer,
)


def file(k):
    return json.loads((sources.HERE / f"{k}.json").read_text())


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(334)
        self.raw = self.rng.uniform(0.05, 1, (65, 13))
        self.raw[:, 0] = self.rng.integers(0, 9, 65)
        self.raw[::2, 2] = 0
        self.raw[:, 6] = self.rng.integers(0, 2, 65)
        self.batch = m.Batch(self.raw, "spain")

    def group(self):
        q = self.rng.normal(size=(70, 10))
        q[:, 0] = self.rng.permutation(70) + 1
        q[:, 1] = self.rng.integers(0, 2, len(q))
        return q

    def test_mid(self):
        np.testing.assert_equal(m.rank([10, 2, 2, 8]), [0.375, -0.25, -0.25, 0.125])
        np.testing.assert_equal(m.rank([1, 1, 1]), [0, 0, 0])
        with self.assertRaises(ValueError):
            m.rank([1, np.nan])

    def test_features(self):
        s = self.batch
        np.testing.assert_equal(s.features("link")[:, :-1], s.features("both"))
        np.testing.assert_equal(s.features("flex_link")[:, :-1], s.features("flex"))
        np.testing.assert_equal(s.features("link")[:, -1], s.sub * s.t)

    def test_hidden(self):
        u = self.raw.copy()
        u[:, [0, 5, 6]] = self.rng.permutation(u[:, [0, 5, 6]])
        other = m.Batch(u, "spain")
        for k in m.MODES:
            np.testing.assert_equal(
                self.batch.features(k, True), other.features(k, True)
            )

    def test_relative(self):
        u = self.raw.copy()
        u[:, 3:5] *= self.rng.uniform(0.05, 3, (65, 1))
        other = m.Batch(u, "spain")
        np.testing.assert_allclose(other.r, self.batch.r)
        self.assertFalse(np.allclose(other.t, self.batch.t))

    def test_shuffle(self):
        a = self.batch
        p = a.permutation(self.rng)
        np.testing.assert_equal(np.sort(p), np.arange(a.n))
        np.testing.assert_equal(a.strata, a.strata[p])
        np.testing.assert_equal(
            a.features("both", shuffle=p)[:, :4], a.features("host")
        )

    def test_alt(self):
        with self.assertRaises(ValueError):
            m.Batch(self.raw, "spain", alt=True)
        u = self.raw.copy()
        u[:3, 7] = np.nan
        self.assertEqual(m.Batch(u, "uk", alt=True).n, (u[3:, 6] > 0).sum())

    def test_duplicate_fit(self):
        s = self.batch
        w = self.rng.integers(1, 4, s.n)
        idx = np.repeat(np.arange(s.n), w)
        x = s.features("link")
        b, p = m.ridge(x, s.y, w, s.folds)
        direct = audit.ls(x[idx], s.y[idx], x, p)
        np.testing.assert_allclose(direct, m.predict(b, x), atol=1e-10)
        repeated, q = m.ridge(x[idx], s.y[idx], np.ones(len(idx)), s.folds[idx])
        self.assertEqual(p, q)
        np.testing.assert_allclose(b, repeated, atol=1e-10)

    def test_audit(self):
        s = self.batch
        r = {"mse": {}, "models": {}}
        for key in ("base", "host", "both"):
            x = s.features(key)
            b, p = m.ridge(x, s.y, np.ones(s.n), s.folds)
            r["mse"][key] = np.mean((m.predict(b, x) - s.y) ** 2)
            r["models"][key] = {"p": p}
        audit.check(self.raw, self.raw, r)
        r["mse"]["both"] += 0.001
        with self.assertRaises(ValueError):
            audit.check(self.raw, self.raw, r)

    def test_strict_endpoints(self):
        x = np.arange(5)[:, None]
        t = np.array([1, 2, 2, 3, 4])
        d = np.array([0, 1, 1, 0, 1])
        vals = survival.paired(x, t, d, np.ones(5, bool), 1)
        np.testing.assert_equal(vals[:, 0], [-2, -3, -1, -2])

    def test_paired_groups(self):
        g = transfer.Group(self.group())
        seen = np.zeros(len(g.i))
        for keep, train, test in robust.blocks(m.split(g.n, 241), g.i, g.j):
            held = set(g.i[test]) | set(g.j[test])
            self.assertFalse(held.intersection(np.flatnonzero(keep)))
            self.assertFalse(held.intersection(set(g.i[train]) | set(g.j[train])))
            seen[test] += 1
        np.testing.assert_equal(seen, np.ones(len(seen)))

    def test_test_labels(self):
        v = self.group()
        alt = v.copy()
        alt[:, 0] = alt[::-1, 0]
        a, b = transfer.Group(v), transfer.Group(alt)
        np.testing.assert_equal(a.z, b.z)
        self.assertFalse(np.array_equal(a.i, b.i))
        source = transfer.Group(self.group())
        first = transfer.evaluate(source, {"a": a, "b": b})
        second = transfer.evaluate(source, {"a": b, "b": b})
        np.testing.assert_equal(first["weights"], second["weights"])
        np.testing.assert_equal(
            first["groups"]["b"]["loss"], second["groups"]["b"]["loss"]
        )

    def test_sign(self):
        g = transfer.Group(self.group())
        q = match.compare(g)
        self.assertAlmostEqual(q["main"], 100 * (1 - q["link"] / q["base"]))
        self.assertAlmostEqual(q["chance"], 100 * (1 - q["link"] / np.log(2)))

    def test_lock(self):
        with (
            patch.object(sources, "LOCK", "wrong"),
            self.assertRaisesRegex(ValueError, "Changed plan"),
        ):
            sources.load(Path("/tmp"))

    def test_primary_failure(self):
        r = file("results")
        for k in ["spain", "uk"]:
            self.assertLess(r[k]["gains"]["both_vs_host"], 5)
            self.assertLess(r[k]["ranges"]["both_vs_host"][0], 0)

    def test_survival(self):
        self.assertEqual(file("survival")["pairs"], 1638)
        self.assertEqual(file("robust")["survival"]["pairs"], 1638)
        self.assertLess(
            file("robust")["survival"]["ranges"]["interaction_vs_both"][0], 0
        )

    def test_cross_cohort(self):
        a, b = file("match"), file("transfer")
        self.assertEqual(len(a["draws"]), 20)
        self.assertTrue(all(x["main"] > 0 for x in a["draws"]))
        self.assertEqual(set(a["other"]), set(b["groups"]))
        self.assertEqual(len(b["groups"]), 14)
        self.assertEqual(sum(x["events"] for x in b["groups"].values()), 431)
        self.assertEqual(sum(t["main"] > 0 for t in a["other"].values()), 3)
        self.assertEqual(
            sum(t["main"] > 0 and t["chance"] > 0 for t in a["other"].values()), 2
        )
        self.assertGreater(b["ranges"]["main"][1], 0)

    def test_demo(self):
        html = demo.render()
        self.assertEqual(html, (sources.HERE / "demo.html").read_text())
        self.assertEqual(html.count('class="tile"'), 34)
        self.assertNotIn("%%", html)
