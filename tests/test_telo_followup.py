"""Synthetic safeguards for prospective inputs, retrospective follow-up scoring."""

import csv
import hashlib
import io
import json
import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np

    from biotwinbench.simulators.telomere_followup import (
        ChangeModel,
        partition,
        select_transition,
    )
    from studies.telomere.longitudinal import adults, demo, evaluate, wash


def sample(i):
    return {
        k: str(v)
        for k, v in zip(
            wash.KEYS,
            [
                i,
                i // 2,
                i // 4,
                "female",
                "Control",
                30,
                155,
                390,
                4,
                390,
                770,
                770,
                1.2,
                0,
                1,
                2,
                1.0,
                0,
                2,
                3,
            ],
            strict=True,
        )
    }


def data(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=wash.KEYS)
    writer.writeheader()
    writer.writerows(rows)
    f.seek(0)
    return wash.parse(f)


@unittest.skipUnless(find_spec("numpy"), "Needs science extra")
class Followup(unittest.TestCase):
    def test_followup_never_enters_baseline(self):
        a = sample(1)
        b = {
            **a,
            "ageday_at3": "1111",
            "ageday_ht3": "1111",
            **dict.fromkeys(wash.LAST, "9"),
        }
        x, y = data([a]), data([b])
        np.testing.assert_array_equal(x.baseline, y.baseline)
        self.assertTrue(np.all(x.change != y.change))

    def test_invalid_timing(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            data([{**sample(1), "ageday_ht3": "389"}])

    def test_repeated_compounds(self):
        v = data([sample(1), sample(2), sample(2)])
        self.assertEqual(v.repeated, 2)
        self.assertEqual(len(v.change), 1)

    def test_cluster_must_stay_together(self):
        with self.assertRaisesRegex(ValueError, "cluster"):
            data([sample(2), {**sample(3), "block": "X"}])

    def test_split_independent_of_order(self):
        a = np.repeat(np.arange(50), 3)
        f = partition(a)
        np.testing.assert_array_equal(f, partition(a[::-1])[::-1])
        self.assertTrue(all(len(set(f[a == g])) == 1 for g in a))

    def test_heldout_targets_cannot_change_own_predictions(self):
        v = data([sample(i) for i in range(80)])
        rng = np.random.default_rng(21)
        v.baseline[:] = rng.normal(size=v.baseline.shape)
        v.change[:] = rng.normal(size=v.change.shape)
        before, _, folds = evaluate.predict(v)
        v.change[folds == 1] += 100
        after, _, _ = evaluate.predict(v)
        for k in before:
            np.testing.assert_equal(before[k][folds == 1], after[k][folds == 1])

    def test_control_columns(self):
        for t in adults.TARGETS[1:]:
            self.assertNotIn("ts_num", adults.columns(t, "technical"))
            self.assertEqual(
                adults.columns(t, "with_ts")[:-1], adults.columns(t, "technical")
            )
            self.assertNotIn("gripaju", adults.columns(t, "no_grip"))
        self.assertNotIn(7, evaluate.design(1, "growth"))
        self.assertNotIn(8, evaluate.design(0, "maternal"))

    def test_unlimited_test_values_do_not_set_imputation(self):
        x = np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 4.0]])
        med = np.nanmedian(x, axis=0)
        valid = np.array([[0.0, np.nan], [1.0, 1e6]])
        np.testing.assert_array_equal(
            adults.transform(valid, med, [1])[0], [0.0, 3.0, 1.0]
        )

    def test_swaps_match_explicit_replacements(self):
        class Mock:
            @staticmethod
            def predict(x):
                return x[:, 0] + x[:, 1]

        s = evaluate.replacements(
            Mock(),
            np.array([[1.0, 2.0], [4.0, 6.0], [3.0, 5.0]]),
            np.zeros(3),
            np.array([0, 0, 1]),
            [1],
        )
        np.testing.assert_equal(s, [49.0, 36.0, np.nan])

    def test_nonlinear_can_capture_interaction(self):
        x = np.random.default_rng(3).normal(size=(200, 2))
        y = x[:, 0] * x[:, 1]
        m = select_transition(x, y, np.arange(200))
        self.assertTrue(m.nonlinear)
        self.assertLess(np.mean((m.predict(x) - y) ** 2), 0.01)
        with self.assertRaises(ValueError):
            ChangeModel.path(x[:3], y, False)

    def test_frozen_plans(self):
        for src, plan in [
            ("results", "PLAN"),
            ("adults", "ADULTS"),
            ("refit", "REFIT"),
        ]:
            raw = (evaluate.HERE / (src + ".json")).read_text()
            for key in ("idsujeto", "dataid", "clusterid", "Sample.ID"):
                self.assertNotIn(key, raw)
            r = json.loads(raw)
            self.assertEqual(
                r["plan"],
                hashlib.sha256(
                    (evaluate.HERE / (plan + ".md")).read_bytes()
                ).hexdigest(),
            )

    def test_decision(self):
        a = json.loads((evaluate.HERE / "adults.json").read_text())
        self.assertFalse(any(a["passed"].values()))
        w = json.loads((evaluate.HERE / "results.json").read_text())
        self.assertEqual(w["people"], 535)
        self.assertFalse(w["tests"]["growth_to_telo"]["passed"])
        self.assertFalse(w["tests"]["telo_to_growth"]["passed"])

    def test_standalone(self):
        self.assertEqual(demo.build(), (evaluate.HERE / "demo.html").read_text())
        self.assertNotIn("<script", demo.build())
