import json
import unittest
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_adjacent as m
from studies.telomere.adjacent import sources
from studies.telomere.adjacent.evaluate import HERE


class TestAdjacent(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.a = rng.normal(size=(28, 2, len(m.GENES)))
        self.b = rng.normal(size=(19, 2, len(m.GENES)))

    def test_masks(self):
        for poly in (False, True):
            a, b = [m.panel(m.summaries(z), poly) for z in (self.a, self.b)]
            res = m.predict(a, b)
            for j in range(a[0].shape[1]):
                changed = self.b.copy()
                changed[:, 0, j + (6 if poly else 0)] *= -3
                alt = m.predict(a, m.panel(m.summaries(changed), poly))
                for k in res:
                    np.testing.assert_array_equal(res[k][:, j], alt[k][:, j])

    def test_match(self):
        a, b = [m.panel(m.summaries(z), False) for z in (self.a, self.b)]
        alt = b[-1].copy()
        alt[:, 0] *= -1
        r = m.predict(a, b)
        s = m.predict(a, b, (a[-1], alt))
        for key in ["context", "other", "tumor"]:
            np.testing.assert_array_equal(r[key][:, 0], s[key][:, 0])
        self.assertFalse(np.allclose(r["paired"], s["paired"]))

    def test_missing_and_ties(self):
        a = m.ranks(np.array([[2, 4], [3, 4], [3, 4]]))
        np.testing.assert_array_equal(a[:, 1], 0)
        np.testing.assert_allclose(a[:, 0], np.array([-2, 1, 1]) / np.sqrt(2))
        with self.assertRaises(ValueError):
            m.ranks(np.array([1.0, np.nan]))

    def test_cox(self):
        r = m.Risk(np.array([1.0, 2.0, 2.0, 4.0, 6.0]), np.array([0, 1, 1, 0, 1]))
        np.testing.assert_array_equal(r.event, [1, 2])
        self.assertEqual(r.terms(np.zeros(5))[0], 0)
        z = np.log([400, 3, 4, 2, 1])
        self.assertAlmostEqual(r.terms(z)[0], np.log(2.5) - 0.5 * np.log(12))
        self.assertEqual(r.order(z), 1.0)
        self.assertEqual(r.order(np.zeros(5)), 0.5)
        self.assertAlmostEqual(r.terms(z + 300)[0], r.terms(z)[0])
        with self.assertRaises(ValueError):
            m.Risk(np.ones(2), np.zeros(2)).terms(np.ones(2))

    def test_future_outcomes_do_not_change_prediction(self):
        x = {"base": self.a[:, 0, :3]}
        y = {"base": self.b[:, 0, :3]}
        a = m.Risk(np.arange(1, 29), np.ones(28))
        r = m.survival((x, a), (y, m.Risk(np.arange(1, 20), np.ones(19))))
        s = m.survival((x, a), (y, m.Risk(np.arange(1, 20), np.zeros(19))))
        np.testing.assert_array_equal(r["base"], s["base"])

    def test_metadata(self):
        rec = [
            ("60", "1", "B", "IIIA", "2", "0", "NA", "NA"),
            ("65", "2", "0", "I", "4", "1", "3", "0"),
        ]
        ids, x, t, y = sources.clinical(rec, False, True)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(x, [[60, 1, 2, 3], [65, 0, 0, 1]])
        np.testing.assert_array_equal(sources.clinical(rec, True, True)[0], [1])
        np.testing.assert_array_equal(t, [2, 4])

    def test_plan(self):
        d = json.loads((HERE / "results.json").read_text())
        self.assertEqual(d["plan"], sha256((HERE / "PLAN.md").read_bytes()).hexdigest())
        for site in ["Singapore", "TCGA"]:
            for target in ["shelterin", "polymerase"]:
                z = d[site][target]
                self.assertAlmostEqual(
                    z["gain"]["context"],
                    100 * (1 - z["mse"]["paired"] / z["mse"]["context"]),
                    places=4,
                )
                self.assertEqual(len(z["by_gene"]), 6 if target == "shelterin" else 2)

    def test_pair_keys(self):
        from studies.telomere.adjacent.replicate import align

        h = [f"L{i}{k}" for i in range(30) for k in ("P", "T")]
        phen = ["tissue: non-tumor", "tissue: HCC"] * 30
        idx = align(h, phen, h[::-1], False)
        np.testing.assert_array_equal(idx[0], [58, 59])
        with self.assertRaises(ValueError):
            align(h, phen[::-1], h, False)
        with self.assertRaises(ValueError):
            align(h, phen, [h[0]] * len(h), False)

    def test_internal_mask(self):
        from studies.telomere.adjacent import within

        self.assertEqual(len(set(within.ALL)), len(within.ALL))
        a = np.random.default_rng(2).normal(size=(32, len(within.ALL)))
        for k in m.POL:
            b = a.copy()
            b[:, within.ALL.index(k)] *= -1
            for u, v in zip(within.design(a)[1:], within.design(b)[1:], strict=True):
                np.testing.assert_array_equal(u, v)

    def test_replication_plans(self):
        rep = json.loads((HERE / "replication.json").read_text())
        for k, v in rep["plans"].items():
            self.assertEqual(sha256((HERE / k).read_bytes()).hexdigest(), v)
        within = json.loads((HERE / "within.json").read_text())
        self.assertEqual(
            sha256((HERE / "WITHIN.md").read_bytes()).hexdigest(), within["plan"]
        )
