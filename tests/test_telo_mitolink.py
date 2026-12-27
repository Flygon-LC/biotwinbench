"""Synthetic checks for short-history transfer, donor scoring and source integrity."""

import io
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if find_spec("numpy"):
    import numpy as np
    from numpy.testing import assert_allclose, assert_array_equal

    from biotwinbench.simulators import telomere_mitolink as m
    from studies.telomere.mitolink import evaluate, sources


def cohort(start=1):
    # Only the preceding change of the second assay predicts the target.
    return [
        (i, np.array([[0, 0, 0, 0], [1, 1, 0, x], [2, 2, x, 0]], float))
        for i in range(start, start + 4)
        for x in (i, -i)
    ]


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class TestMitoLink(unittest.TestCase):
    def test_dates_and_complete_measurements_required(self):
        _, v = cohort()[0]
        for invalid in (v[:2], v[:, :3], v[[0, 1, 1]], v[::-1], v * np.nan):
            with self.assertRaises(ValueError):
                m.Windows.make([(0, invalid)])

    def test_reverse_swaps_both_assay_histories_and_caps_extrapolation(self):
        v = np.array([[1, 0, 5, 8], [3, 1, 4, 10], [4, 3, 1, 9], [9, 7, 2, 5]])
        a = m.Windows.make([(0, v)])
        b = m.Windows.make([(0, v)], reverse=True)
        assert_array_equal(a.y, [-3, 1])
        assert_array_equal(b.y, [-1, -4])
        assert_array_equal(a.first, [True, False])
        assert_array_equal(a.x[1, 6:9], [-3, -4, -9])
        assert_array_equal(a.x[1, 9:13], [2, 2, 10, 3])
        assert_array_equal(a.x[1, 13:], [-1, 1, -3])
        assert_array_equal(a.x[:, 6:9], b.x[:, 13:])
        assert_array_equal(a.x[:, 13:], b.x[:, 6:9])

    def test_future_measurements_cannot_change_tuning_or_first_predictions(self):
        rows = [(i, np.vstack([v, [4, 3, i, -i]])) for i, v in cohort()]
        changed = [(i, v.copy()) for i, v in rows]
        for i, v in changed:
            if i == 1:
                v[2:, 1:] += [400, 900, -200]
        for reverse in (False, True):
            a = m.Windows.make(rows, reverse)
            b = m.Windows.make(changed, reverse)
            train, held = next(a.split())
            first = held & a.first
            self.assertTrue(np.all(a.y[first] != b.y[first]))
            assert_array_equal(a.x[first], b.x[first])
            assert_array_equal(a.extra[first], b.extra[first])
            p, penalties = m.predict(train, a.subset(held))
            q, other = m.predict(train, b.subset(held))
            self.assertEqual(penalties, other)
            for name in p:
                assert_array_equal(p[name][a.first[held]], q[name][a.first[held]])
            for name in ("linked", "growth"):
                assert_array_equal(m.local(a, name)[first], m.local(b, name)[first])

    def test_substitute_uses_latest_other_series_of_same_donor_and_averages_ties(self):
        def path(days, values):
            return np.column_stack([days, days, days, values])

        rows = [
            ("A", path([0, 2, 5, 9, 12], [1, 1, 1, 1, 1])),
            ("A", path([0, 3, 5, 6], [0, 1, 5, 15])),
            ("A", path([4, 5], [0, 2])),
            ("B", path([0, 2, 5, 9], [0, 90, 180, 270])),
        ]
        d = m.Windows.make(rows)
        target = d.subset(d.series == 0)
        self.assertTrue(np.isnan(target.extra[0]).all())
        with self.assertRaises(ValueError):
            target.substitute()
        # At day 5 average [4, 5, 8] and [2, 2, 6]. At day 9 use day 6.
        eligible = target.subset(np.isfinite(target.extra[:, 0]))
        alt = eligible.substitute()
        assert_allclose(alt.x[:, 13:], [[3, 3.5, 7], [10, 15, 30]])
        assert_array_equal(alt.x[:, :13], eligible.x[:, :13])
        assert_array_equal(alt.y, eligible.y)

    def test_donor_then_series_then_forecast_weights_and_holdout(self):
        v = np.column_stack([np.arange(5)] * 4)
        d = m.Windows.make([("A", v[:3]), ("B", v[:4]), ("A", v)])
        assert_allclose(d.w, [1 / 4] * 3 + [1 / 12] * 3)
        assert_allclose(d.subset(d.first).w, [1 / 4, 1 / 2, 1 / 4])
        err, stats = evaluate.scores(d, {"p": d.y + [2, -4, 0, 1, -2, 3]})
        assert_allclose(err["p"], [13 / 3, 8])
        self.assertAlmostEqual(stats["p"]["mse"], 37 / 6)
        self.assertAlmostEqual(stats["p"]["mae"], 2)
        for train, held in d.split():
            self.assertEqual(train.n, 1)
            self.assertFalse(set(train.donor) & set(d.donor[held]))
            self.assertAlmostEqual(train.w.sum(), 1)
            with self.assertRaises(ValueError):
                m.tune(train, "linked")

    def test_bootstrap_resamples_paired_donor_losses(self):
        # Single-donor draws have gains of -25% and 50%. Mixed draws use the
        # relative reduction in total loss, which differs from the mean gain.
        result = evaluate.comparison(np.array([4, 12]), np.array([5, 6]))
        self.assertEqual(result["wins"], 1)
        self.assertAlmostEqual(result["gain"], 31.25)
        assert_allclose(result["interval"], [-25, 50])

    def test_specificity_required_even_if_primary_controls_pass(self):
        train = m.Windows.make(cohort(6))
        rows = cohort()
        # The fifth donor has no second series for substitution.
        result = evaluate.report(train, m.Windows.make(rows + cohort(5)[:1]))
        self.assertTrue(result["passes"])
        specific = result["specificity"]
        self.assertEqual((specific["donors"], specific["forecasts"]), (4, 8))
        self.assertEqual(specific["vs_other"]["wins"], 4)
        self.assertAlmostEqual(specific["scores"]["growth"]["mse"], 7.5)
        self.assertAlmostEqual(result["scores"]["growth"]["mse"], 11)
        # Two identical histories per donor tie the wrong-series comparison.
        tied = evaluate.report(train, m.Windows.make(rows[::2] * 2))
        for name in ("zero", "average", "growth", "growth_quadratic"):
            self.assertTrue(tied["checks"][name]["passes"])
        self.assertGreater(tied["local"]["gain"], 0)
        self.assertEqual(tied["specificity"]["vs_other"]["gain"], 0)
        self.assertFalse(tied["passes"])

    def test_plan_checked_before_cache_access(self):
        plan = (evaluate.HERE / "PLAN.md").read_bytes()
        self.assertEqual(sha256(plan).hexdigest(), evaluate.PLAN)
        with (
            patch.object(evaluate, "PLAN", "changed"),
            patch.object(sources, "cache") as cache,
        ):
            with self.assertRaisesRegex(ValueError, "Plan mismatch"):
                evaluate.build("unused")
            cache.assert_not_called()


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class TestMitoLinkCache(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "fixture"
        files = {"fixture": ("https://example.invalid", sha256(b"data").hexdigest())}
        self.enterContext(patch.object(sources, "FILES", files))
        self.open = self.enterContext(patch.object(sources, "urlopen"))

    def test_rejects_checkout_shared_directory_and_symlink(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            sources.cache(evaluate.HERE, download=True)
        self.root.chmod(0o750)
        with self.assertRaisesRegex(ValueError, "Private"):
            sources.cache(self.root, download=True)
        self.root.chmod(0o700)
        self.path.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "symlink"):
            sources.cache(self.root, download=True)
        self.open.assert_not_called()

    def test_hash_checked_before_install_and_on_reuse(self):
        self.open.side_effect = [io.BytesIO(b"changed"), io.BytesIO(b"data")]
        with self.assertRaisesRegex(ValueError, "Download changed"):
            sources.cache(self.root, download=True)
        self.assertEqual(list(self.root.iterdir()), [])
        sources.cache(self.root, download=True)
        self.assertEqual(self.path.read_bytes(), b"data")
        self.assertEqual(sources.cache(self.root), self.root.resolve())
        self.path.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            sources.cache(self.root)
        self.assertEqual(self.open.call_count, 2)
