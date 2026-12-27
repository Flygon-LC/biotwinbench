import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

from biotwinbench.simulators.telomere_fusions import (
    auc,
    exchange,
    fit,
    folds,
    match,
    peers,
    source_rank,
)
from studies.telomere.fusions import replay, source, transport


class TestFusions(unittest.TestCase):
    def test_centered(self):
        y = np.arange(9.0)
        x = np.column_stack([y, 1 + y**2])
        m = x.mean(0)
        z = (x - m) / x.std(0)
        b = np.linalg.lstsq(
            np.vstack([z, np.eye(2)]), np.r_[y - y.mean(), 0, 0], rcond=None
        )[0]
        np.testing.assert_allclose(fit(x, y, x, False), z @ b + y.mean())

    def test_logistic(self):
        x = np.arange(8.0)[:, None]
        y = np.array([0, 1, 0, 0, 1, 1, 0, 1])
        p = fit(x, y, x)
        z = (x[:, 0] - x.mean()) / x.std()
        self.assertAlmostEqual(sum(expit(p) - y), 0)
        self.assertAlmostEqual((expit(p) - y) @ z + np.std(p), 0)

    def test_data_separation(self):
        x = np.array([[np.nan], [2.0], [4.0]])
        y = [0, 1, 0]
        self.assertAlmostEqual(fit(x, y, [[np.nan]])[0], fit(x, y, [[3.0], [1e9]])[0])

    def test_bad_design(self):
        for y in ([0, 0], [0, np.nan], [0, 1, 0]):
            with self.assertRaises(ValueError):
                fit([[1], [1]], y, [[2]])

    def test_auc_ties(self):
        self.assertEqual(auc([1, 0, 0], [1, 0, 1]), 0.75)

    def test_rank(self):
        self.assertEqual(source_rank(list("aabb"), [1, 1, 0, 0]), [2, 2])
        self.assertEqual(source_rank(list("aabb"), [1, 0, 0, 0]), [2, 3])

    def test_pairs(self):
        m = match(list("babab"), np.array([1, 2, 3, 1, 2]))
        np.testing.assert_equal(m, [[3, 1], [0, 4]])
        y = np.arange(5.0)
        self.assertEqual(exchange(y, y, y, m, np.random.default_rng(1)), 1)

    def test_folds(self):
        g = np.repeat(["a", "b"], 11)
        s = folds(g, np.random.default_rng(1))
        for k in np.unique(g):
            self.assertEqual(set(np.bincount(s[g == k])), {2, 3})

    def test_exclusion(self):
        x = np.arange(14.0)
        group = ["a"] * 10 + ["b"] * 4
        r = peers(x, group)
        self.assertTrue(np.isnan(r[10:]).all())
        for i in range(10):
            self.assertEqual(r[i], np.delete(x[:10], i).mean())

    def test_no_blood_input(self):
        t = list(np.arange(23, dtype=float) + 1)
        t[8] = "d"
        t[11] = "tumor"
        m = {"d": ("test-US", t)}
        u = t.copy()
        before = transport.tumor_inputs([(t, u)], m)
        t[18] += 1
        u[1:8] = [42] * 7
        after = transport.tumor_inputs([(t, u)], m)
        for a, b in zip(before[:2], after[:2], strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertNotEqual(before[2][0], after[2][0])

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "reply.xlsx"
            with self.assertRaises(FileNotFoundError):
                source.fetch(f.parent, f.name, False)
            f.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                source.fetch(f.parent, f.name, True)

    def test_no_many_to_one(self):
        with self.assertRaises(ValueError):
            source.key([[1, 2], [1, 3]], 0)

    def test_locks(self):
        for name, digest in {"PLAN.md": replay.LOCK, **replay.LOCKS}.items():
            self.assertEqual(
                sha256((replay.ROOT / name).read_bytes()).hexdigest(), digest
            )

    def test_aggregate(self):
        r = json.loads((replay.ROOT / "results.json").read_bytes())
        self.assertTrue(
            all(not a["full_over_strong"]["pass"] for a in r["assay"].values())
        )
        for models in r["peers"].values():
            for d in models.values():
                a, b, p, *_ = d["mse"]
                for term, expected in [
                    ("self", b / a),
                    ("peers", p / a),
                    ("self_over_peers", b / p),
                ]:
                    self.assertAlmostEqual(
                        100 * (1 - expected), d[term]["pct"], places=3
                    )
