"""Risk sets, linkage, independence and archival checks for the survey comparisons."""

import json
import unittest
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_survival import (
    Reference,
    cumulative,
    events,
    features,
    logistic,
    pair,
    routine_design,
    routine_pair,
)
from studies.telomere.survival import demo, evaluate, replicate, sources


class SurvivalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9000)
        self.x = rng.lognormal(size=(110, 18))
        self.x[:, 0] = rng.integers(40, 80, 110)
        self.x[:, [1, 3, 4]] = rng.integers(0, 2, (110, 3))
        self.y = np.maximum.accumulate(
            (rng.random((90, 3)) < 0.18).astype(float), axis=1
        )
        self.unit = np.column_stack([np.repeat([1, 2, 3], 6), [1, 1, 1, 2, 2, 2] * 3])

    def test_death_leaves_risk_set(self):
        mask, target = events(np.array([[0, 1, 1], [1, 1, 1], [0, 0, 0]]))
        np.testing.assert_array_equal(mask.sum(1), [2, 1, 3])
        np.testing.assert_array_equal(target, [0, 1, 1, 0, 0, 0])
        with self.assertRaises(ValueError):
            events(np.array([[1, 0]]))

    def test_survival_product(self):
        np.testing.assert_allclose(
            cumulative(np.array([[0.1, 0.5, 0.5]])), [[0.1, 0.55, 0.775]]
        )
        with self.assertRaises(ValueError):
            cumulative(np.array([[-0.1]]))

    def test_unpenalized_intercepts(self):
        z = np.eye(2).repeat(4, axis=0)
        b = logistic(z, np.array([1, 0, 0, 0, 0, 1, 1, 1]), 0.03, 2)
        np.testing.assert_allclose(b, [-np.log(3), np.log(3)], atol=1e-7)

    def test_training_reference_only(self):
        obj = Reference.fit(self.x[:90])
        a = obj.values(self.x[90:])
        self.x[-1] *= 100
        np.testing.assert_allclose(a[:-1], obj.values(self.x[90:])[:-1])
        with self.assertRaises(ValueError):
            Reference.fit(self.x[:, :17])

    def test_routine_predictions_unchanged(self):
        a, b = self.x[:90], self.x[90:]
        ref = Reference.fit(a)
        x, z = routine_design(a, b[:, :17])
        for key in ("background", "blood", "chemistry", "routine", "flex"):
            pred = pair(ref.values(a), ref.values(b), self.y, key)[0](0.003)[0]
            future = routine_pair(x, z, self.y, key)(0.003)[0]
            np.testing.assert_allclose(future, pred, atol=1e-10)
            self.assertTrue((np.diff(pred, axis=1) >= 0).all())

    def test_no_telomere_in_routine(self):
        x = Reference.fit(self.x).values(self.x)
        for m in ("routine", "flex", "blood", "chemistry"):
            np.testing.assert_array_equal(features(x, m, 3), features(x[:, :17], m, 3))

    def test_groups_remain_intact(self):
        folds = evaluate.folds(self.unit)
        np.testing.assert_array_equal(folds[::3], folds[1::3])
        w = evaluate.resample(self.unit, 200, np.random.default_rng(589))
        np.testing.assert_array_equal(w[:, ::3], w[:, 2::3])
        self.assertTrue((w.reshape(200, 3, 6).sum(2) == 6).all())

    def test_pins(self):
        self.assertEqual(len(sources.FILES), 16)
        self.assertEqual(len(sources.LATER_FILES), 21)
        for name, key in (("PLAN", evaluate.PLAN), ("REPLICATION", replicate.PLAN)):
            self.assertEqual(
                sha256((evaluate.HERE / (name + ".md")).read_bytes()).hexdigest(), key
            )

    def test_aggregate_decisions(self):
        early = json.loads((evaluate.HERE / "results.json").read_text())
        self.assertFalse(early["primary_pass"])
        self.assertFalse(early["specific_pass"])
        late = json.loads((evaluate.HERE / "later.json").read_text())
        self.assertTrue(late["panels_pass"])
        self.assertFalse(late["interactions_pass"])
        self.assertEqual(sum(c["n"] for c in late["cycles"]), 8002)
        for row in late["cycles"]:
            base = np.mean(row["models"]["flex"]["brier"])
            self.assertTrue(
                all(np.mean(row["models"][m]["brier"]) > base for m in replicate.SINGLE)
            )
            self.assertGreater(
                row["models"]["flex"]["predicted"][1], row["observed"][1]
            )
        self.assertEqual((evaluate.HERE / "demo.html").read_text(), demo.render())
