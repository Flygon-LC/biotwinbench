"""Synthetic checks, explicit refits and frozen research report checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from biotwinbench.simulators import telomere_checkpoint as model
from biotwinbench.simulators import telomere_proliferation as kernel
from studies.telomere.checkpoint import (
    audit,
    evaluate,
    outside,
    proliferation,
    sources,
    view,
)


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(48)
        self.x = rng.normal(size=(12, 8))
        self.y = rng.normal(size=12)
        self.gram = kernel.gram(self.x, 9, [0, 1, 2])

    def test_plans(self):
        self.assertEqual(sources.digest(view.ROOT / "PLAN.md"), evaluate.PLAN)
        self.assertEqual(
            sources.digest(view.ROOT / "PROLIFERATION.md"), proliferation.PLAN
        )

    def test_nested(self):
        audit.check_cases(
            np.column_stack([self.x, np.ones(12), self.y]), self.x[:6, :4]
        )

    def test_heldout(self):
        start = model.nested(self.x, self.y, product=True)[5]
        self.y[5] = 1000
        self.assertAlmostEqual(start, model.nested(self.x, self.y, product=True)[5])

    def test_invariance(self):
        self.x[:, 1] = 1
        a = model.nested(self.x, self.y, product=True, squares=True)
        b = model.nested(self.x * 10 + 4, self.y, product=True, squares=True)
        np.testing.assert_allclose(a, b)

    def test_missing(self):
        self.x[1, 0] = np.nan
        with self.assertRaises(ValueError):
            model.nested(self.x, self.y)
        with self.assertRaises(ValueError):
            model.midrank(self.x[:, 0])
        with self.assertRaises(ValueError):
            model.nested(self.x[:4], self.y[:4])

    def test_rank_transfer(self):
        train = self.x[:8, :2]
        test = self.x[8:, :2]
        val = model.transfer(train, self.y[:8], test)
        np.testing.assert_allclose(
            val * 2 + 1, model.transfer(train, self.y[:8], test * 2 + 1)
        )
        with self.assertRaises(ValueError):
            model.transfer(train, self.y[:8], test * 0)

    def test_press(self):
        audit.check_kernel(self.gram[:9], self.y[:9])
        coef = np.linalg.lstsq(
            np.vstack(
                [self.x[:9, :3] - self.x[:9, :3].mean(0), np.eye(3) * np.sqrt(3)]
            ),
            np.r_[self.y[:9] - self.y[:9].mean(), np.zeros(3)],
            rcond=None,
        )[0]
        direct = (self.x[9:, :3] - self.x[:9, :3].mean(0)) @ coef + self.y[:9].mean()
        np.testing.assert_allclose(kernel.forecast(self.gram, self.y[:9]), direct)

    def test_unseen(self):
        self.assertEqual(proliferation.mse(np.ones(5), np.ones(5)), 0.0)
        v = np.arange(5)
        self.assertAlmostEqual(proliferation.mse(v, -v), 4.0)
        self.assertAlmostEqual(proliferation.mse(v, np.ones(5)), 1.0)

    def test_group_deletion(self):
        count = np.array([0, 1, 1, 2, 3, 1, 0, 1, 0, 4, 1, 2])
        x = np.column_stack(
            [np.ones(12), self.x[:, 0], self.x[:, 0] ** 2, self.x[:, 1]]
        )
        dup = np.repeat(np.arange(12), count)
        err = []
        for i in dup:
            other = dup[dup != i]
            err.append(
                (
                    self.y[i]
                    - x[i] @ np.linalg.lstsq(x[other], self.y[other], rcond=None)[0]
                )
                ** 2
            )
        a = audit.group_mse(np.expm1(x[:, 1]), np.expm1(self.y), x[:, 3], count[None])
        self.assertAlmostEqual(a[0], np.mean(err))

    def test_digest_failure(self):
        with TemporaryDirectory() as root:
            (Path(root) / "cll.docx").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                sources.verify(root)

    def test_report(self):
        r = json.loads((view.ROOT / "results.json").read_text())
        self.assertFalse(r["primary"]["tests"]["rna"]["pass"])
        self.assertEqual(r["transfer"]["adjusted"]["as_good"], 313)
        p = json.loads((view.ROOT / "proliferation.json").read_text())
        self.assertEqual(p["weights"]["both"]["link"], 0.0)
        self.assertEqual(p["reports"]["stain"]["n"], 84)
        self.assertEqual(p["reports"]["rna"]["n"], 81)
        self.assertTrue(
            all(
                v["gain"] == 0.0
                for r in p["reports"].values()
                for v in r["tests"].values()
            )
        )

    def test_demo(self):
        self.assertEqual(view.render(), (view.ROOT / "demo.html").read_text())
        self.assertEqual(view.render().count("<article>"), 4)
        self.assertIn("−0.40%", view.render())


class TestOutside(unittest.TestCase):
    def test_rehearsal(self):
        result = outside.run(outside.invented(), synthetic=True)
        self.assertIn("synthetic", result["source"])
        self.assertTrue(result["activity_criterion_met"])
        self.assertNotIn("key", result)

    def test_no_marker(self):
        a = outside.invented()
        a[:, 4] = 0
        err = outside.errors(a, np.arange(len(a)))
        np.testing.assert_allclose(err[:, 2], err[:, 3])
        np.testing.assert_allclose(err[:, 4], err[:, 5])

    def test_grouped(self):
        a = outside.invented()
        draw = np.r_[np.arange(len(a)), 0, 5, 0, 0, 5, 2]
        first = outside.errors(a, draw)
        a[0, -1] += 9
        second = outside.errors(a, draw)
        np.testing.assert_allclose(first[draw == 0] - second[draw == 0], 9.0)
        np.testing.assert_allclose(first[draw == 5], second[draw == 5])

    def test_local_inputs(self):
        a = outside.invented()
        with self.assertRaises(ValueError):
            outside.run(a[:20])
        a[1, 3] = 110
        with self.assertRaises(ValueError):
            outside.run(a)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "mock.csv"
            head = ",".join(outside.HEADER) + "\n"
            row = "alias,56,0,7,35,2,6\n"
            path.write_text(head + row + row)
            with self.assertRaises(ValueError):
                outside.read(path)
            path.write_text(head + row + row.replace("alias", "second"))
            x = outside.read(path)
            self.assertEqual(x.shape, (2, 6))
            path.write_text(head + row.replace(",7,", ",bad,"))
            with self.assertRaisesRegex(ValueError, "numeric fields required"):
                outside.read(path)
