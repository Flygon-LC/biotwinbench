"""Synthetic tests of the six-month weight and assay study."""

import io
import json
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

AVAILABLE = find_spec("numpy") and find_spec("openpyxl")
if AVAILABLE:
    import numpy as np
    from numpy.testing import assert_allclose, assert_array_equal
    from openpyxl import Workbook

    from biotwinbench.simulators import telomere_weightlink as model
    from studies.telomere.weightlink import evaluate, sources


def synthetic():
    rng = np.random.default_rng(710)
    n = 60
    start, extra, age, duration = rng.normal(size=(4, n))
    return {
        "group": np.repeat([1, 2, 3], n // 3),
        "cluster": np.arange(n),
        "age": age,
        "duration": duration,
        "sex": rng.integers(0, 2, n),
        "weight0": start,
        "weight1": start + 3 * extra,
        "T": extra,
        "U": extra - 2 * start,
    }


@unittest.skipUnless(AVAILABLE, "Requires NumPy and openpyxl")
class TestWeightLink(unittest.TestCase):
    def test_folds_and_draws_never_split_a_cluster(self):
        group = np.repeat([1, 2], 6)
        cluster = np.arange(len(group))
        cluster[1] = cluster[0]
        folds = model.stratify(group, cluster, 5, np.random.default_rng(1))
        self.assertEqual(folds[0], folds[1])
        for g in (1, 2):
            assert_array_equal(np.unique(folds[group == g]), np.arange(5))
        w = evaluate.resamples(group, cluster)
        assert_array_equal(w[:, 0], w[:, 1])
        assert_array_equal(w[:, 1:6].sum(axis=1), 5)
        assert_array_equal(w[:, 6:].sum(axis=1), 6)
        cluster[-1] = cluster[0]
        with self.assertRaises(ValueError):
            model.stratify(group, cluster, 5, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            evaluate.resamples(group, cluster)

    def test_held_out_outcomes_cannot_affect_tuning_or_forecasts(self):
        data = synthetic()
        train, test = np.arange(40), np.arange(40, 60)
        for target in ("weight", "assay"):
            t = model.Task.make(data, target)
            changed = {k: x.copy() for k, x in data.items()}
            changed["U"][test] += 100
            changed["weight1"][test] -= 500
            other = model.Task.make(changed, target)
            assert_array_equal(t.continuous, other.continuous)
            pred = t.predict(train, test, np.random.default_rng(8))
            assert_array_equal(
                pred, other.predict(train, test, np.random.default_rng(8))
            )
            assert_array_equal(pred[:, 0], t.continuous[test, 0])
            err = np.mean((pred - t.y[test, None]) ** 2, axis=0)
            self.assertLess(err[2], 0.001 * err[1])
            with self.assertRaisesRegex(ValueError, "cluster"):
                t.predict(train, train[-1:], np.random.default_rng(8))

    def test_control_design_ignores_extra_input_and_unseen_group_is_average(self):
        data = synthetic()
        t = model.Task.make(data, "weight")
        train = np.arange(35)
        a = t.design(train, False, False)
        assert_allclose(a[train].mean(axis=0), 0, atol=1e-13)
        assert_allclose(a[40:, -2:], 0, atol=1e-13)
        q = t.design(train, False, True)
        changed = model.Task.make(data | {"T": data["T"] ** 3}, "weight")
        assert_array_equal(changed.design(train, False, True), q)
        outside = synthetic()
        outside["age"][35:] += 100
        other = model.Task.make(outside, "weight")
        assert_array_equal(other.design(train, False, True)[train], q[train])

    def test_ridge_grid_matches_independent_normal_equations(self):
        t = model.Task.make(synthetic(), "assay")
        train, test = np.arange(40), np.arange(40, 60)
        x = t.design(train, True, True)
        grid = t.grid(train, test, True, True)
        reference = []
        for offset in (np.zeros(len(x)), t.continuous[:, 0]):
            y = (t.y - offset)[train]
            for penalty in model.PENALTIES:
                beta = np.linalg.solve(
                    x[train].T @ x[train] + len(train) * penalty * np.eye(x.shape[1]),
                    x[train].T @ (y - y.mean()),
                )
                reference.append(x[test] @ beta + y.mean() + offset[test])
        assert_allclose(grid, np.column_stack(reference), atol=1e-11)

    def test_paired_uncertainty_averages_losses_before_resampling(self):
        # The second repetition reverses sign. Averaging predictions would erase all errors.
        err = np.array([[1, 2, 1, 2, 1], [1, 1, 2, 1, 2]], float)
        s = evaluate.score(np.stack((err, -err)), np.ones(2), np.arange(2))
        self.assertAlmostEqual(s["errors"]["linear"]["mae"], 1.5)
        self.assertAlmostEqual(s["errors"]["linear"]["rmse"], 2.5**0.5)
        pair = s["comparisons"]["linked_vs_linear"]
        self.assertEqual(pair["gain"], 0)
        assert_allclose(pair["interval"], [-300, 75])
        self.assertFalse(pair["passes"])

    def test_frozen_plan_and_replay_comparison(self):
        packet = json.loads((evaluate.HERE / "results.json").read_text())
        self.assertEqual(packet["plan"], evaluate.PLAN)
        self.assertEqual(packet["workbook"], sources.SHA256)
        self.assertEqual(
            sha256((evaluate.HERE / "PLAN.md").read_bytes()).hexdigest(), evaluate.PLAN
        )
        with (
            patch.object(evaluate, "PLAN", "bad"),
            patch.object(sources, "load") as read,
        ):
            with self.assertRaisesRegex(ValueError, "Plan mismatch"):
                evaluate.build("unused")
            read.assert_not_called()
        with self.assertRaises(AssertionError):
            evaluate.verify({"gain": 2.0}, {"gain": 3.0})


def workbook(misalign=False):
    """Four invented records, one repeated profile and two incomplete triplets."""
    book = Workbook(write_only=True)
    assay, clinical = book.create_sheet("3-Gr+"), book.create_sheet("n=107")
    clinical.append(["header"] * 9)
    for i, (g, order) in enumerate([(1, 1), (2, 1), (3, 1), (3, 2)]):
        p = min(i, 2)
        ct = [10 + p] * 3 + [11 + p] * 3 + [21] * 3 + [23 + p] * 3
        if i < 2:
            ct[6] = "n/a"
        means = [10 + p, 11 + p, 21, 23 + p]
        assay.append([None, None, order] + ct + means + [11 - p, 12, 1 + p])
        clinical.append([g, 60, 55, 50, 1, 4, 5, 1 + p + int(misalign), 2 ** (1 + p)])
    buf = io.BytesIO()
    book.save(buf)
    return buf.getvalue()


@unittest.skipUnless(AVAILABLE, "Requires NumPy and openpyxl")
class TestWeightLinkSource(unittest.TestCase):
    def test_recompute_ct_exclude_both_duplicates_and_reject_misalignment(self):
        with (
            patch.object(sources, "GROUP_SIZES", (1, 1, 2)),
            patch.object(sources, "_source") as src,
        ):
            src.return_value = workbook()
            data = sources.load("unused")
            assert_array_equal(data["T"], [11, 10, 9, 9])
            assert_array_equal(data["U"], [12] * 4)
            assert_array_equal(data["ambiguous"], [False, False, True, True])
            assert_array_equal(data["cluster"], [0, 1, 2, 2])
            self.assertEqual(sources.qc(data)["partial"], 2)
            src.return_value = workbook(misalign=True)
            with self.assertRaisesRegex(ValueError, "order"):
                sources.load("unused")

    def test_download_pin_and_private_cache(self):
        raw = workbook()
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr(sources.MEMBER, raw)
        with (
            TemporaryDirectory() as tmp,
            patch.object(sources, "SIZE", len(raw)),
            patch.object(sources, "SHA256", sha256(raw).hexdigest()),
            patch.object(sources.subprocess, "run") as fetch,
        ):
            fetch.return_value.stdout = archive.getvalue()
            folder = Path(tmp) / "cache"
            with self.assertRaisesRegex(ValueError, "outside"):
                sources._source(evaluate.HERE, True)
            with (
                patch.object(sources, "SHA256", "bad"),
                self.assertRaisesRegex(ValueError, "Downloaded"),
            ):
                sources._source(folder, True)
            path = folder / "kz.xlsx"
            self.assertFalse(path.exists())
            self.assertEqual(sources._source(folder, True), raw)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            self.assertEqual(sources._source(folder, False), raw)
            path.write_bytes(b"0" * len(raw))
            with self.assertRaisesRegex(ValueError, "Cached"):
                sources._source(folder, False)
            path.unlink()
            path.symlink_to(folder / "absent")
            with self.assertRaisesRegex(ValueError, "symlink"):
                sources._source(folder, True)
            folder.chmod(0o750)
            with self.assertRaisesRegex(ValueError, "Private"):
                sources._source(folder, False)
