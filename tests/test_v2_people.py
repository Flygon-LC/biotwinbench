"""Invented participant-level data for the post-freeze RMS check."""

import copy
import hashlib
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import check_v2_people as check


def zero(n):
    return {
        "a": [[0] * n for _ in range(n)],
        "b": [[0] * n for _ in range(n)],
        "bias": [0] * n,
    }


class CheckPeopleTest(unittest.TestCase):
    def test_standardization_uses_two_early_training_visits(self):
        train = [[[1], [3], [19], [100]], [[3], [1], [21], [-1000]]]
        test = [[[0], [3], [28], [7]]]
        fit, held = check.standardized(train, test)
        self.assertEqual(fit[0][:2], [[-1], [1]])
        self.assertEqual(held[0], [[-2], [1], [26], [5]])
        test[0][0][0] += 100
        self.assertEqual(check.standardized(train, test)[0], fit)

    def test_recursion_masks_own_history_only(self):
        model = zero(2)
        model["a"] = [[0, 1], [2, 0]]
        model["b"] = [[1, 0], [0, 1]]
        history = [[1, 5], [3, 7]]
        # With first channel masked, visit three is [7, 9], then 7+9+7.
        pred = check.simulate(history, model, 0, masked=True)
        self.assertEqual(pred, [7, 23])
        self.assertEqual(check.simulate(history, model, 1, masked=True), [6, 22])
        self.assertEqual(check.simulate(history, model, 0, disconnected=True), [5, 7])
        self.assertEqual(history, [[1, 5], [3, 7]])
        train = [[[0, 0]] * 4]
        original = [*history, [7, -123], [23, 8]]
        changed = [*history, [2, 55], [23, -999]]
        # No true third reading can affect the fourth forecast.
        data = check.errors((train, [original, changed]), model, [0], True)
        self.assertEqual(data["full"], [0, 12.5])
        self.assertEqual(data["disconnected"], data["persistence"])
        self.assertEqual(data["local"], data["persistence"])

    def test_local_ridge_and_masked_intercept(self):
        train = [[[x], [y], [4 + 2 * x], [5 + y]] for x in (-1, 1) for y in (-1, 1)]
        self.assertEqual(check.local_ridge(train, 0, False), [(4, 1.6, 0), (5, 0, 0.8)])
        self.assertEqual(check.local_ridge(train, 0, True), [(4, 0, 0), (5, 0, 0)])

    @patch.object(check, "DRAWS", 100)
    def test_cohort_weights_and_shared_resamples(self):
        groups = {
            "a": {"full": [1, 1], "same": [1, 1], "ref": [4, 4]},
            "b": {"full": [1, 8, 6], "same": [1, 8, 6], "ref": [4, 4, 4]},
        }
        report = check.compare(groups)
        self.assertEqual(report, check.compare(groups))
        self.assertAlmostEqual(report["rms"]["full"], math.sqrt(3))
        self.assertEqual(report["rms"]["ref"], 2)
        self.assertTrue(all(x == 0 for x in report["full_minus"]["same"].values()))
        ref = report["full_minus"]["ref"]
        self.assertAlmostEqual(ref["difference"], math.sqrt(3) - 2)
        self.assertLess(ref["p025"], ref["p975"])

    @patch.object(check, "DRAWS", 10)
    def test_mock_archive_skips_unranked_and_checks_rms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dims = {"comet": 4, "ipop": 6, "pbc": 4}
            model = {"packet_id": "p", "cohorts": {k: zero(n) for k, n in dims.items()}}
            raw = json.dumps(model).encode()
            (root / "submissions").mkdir()
            (root / "submissions" / "m.json").write_bytes(raw)

            def write(name, obj):
                (root / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")

            write("manifest", {"files": {"m": hashlib.sha256(raw).hexdigest()}})
            write(
                "results",
                {
                    "packet_id": "p",
                    "rows": [{"slug": "n", "rank": None}, {"slug": "m", "rank": 1}],
                },
            )
            stats = {"longitudinal": {"rms": 1}, "coupling": {"rms": 1}}
            entries = {
                "m": {"full": stats, "uncoupled": stats},
                "local": {"full": stats},
                "reference": {"full": stats},
            }
            write("diagnostics", {"entries": entries})
            data = {}
            for k, n in dims.items():
                visits = [[0] * n, [0] * n, [1] * n, [1] * n]
                # Immune channels are omitted from the longitudinal component.
                if k == "comet":
                    visits[2][2:] = [999, 999]
                data[k] = ([[[0] * n] * 4], [visits])
            report = check.check(root, data)
            self.assertEqual(set(report["entries"]), {"m"})
            self.assertEqual(report["max_abs_archive_rms_difference"], 0)
            wrong = copy.deepcopy(entries)
            wrong["m"]["full"]["longitudinal"]["rms"] = 2
            write("diagnostics", {"entries": wrong})
            with self.assertRaisesRegex(ValueError, "RMS mismatch"):
                check.check(root, data)
