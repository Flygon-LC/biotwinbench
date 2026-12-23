"""Offline checks on invented inputs. No study data are needed for these tests."""

import math
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import build_linked_sources as linked


def mobility():
    return {
        "Handgrip at baseline": 31,
        "30s chair stand at baseline": 15,
        "Up and go at baseline": 6,
        "6MWT at baseline": 420,
        "Age at baseline": 72,
        "Gender": 1,
        "BMI at baseline": 25,
        "Handgrip at follow up": 30,
        "30s chairstand at follow up": 14,
        "Up and go at follow up": 7,
        "6MWT at follow up": 407,
        "vitamin D level": 999,
        "Age at follow up": 999,
        "BMI at follow up": 999,
        "rs7975232_ApaI": 1,
        "rs2228570_FokI": 2,
        "rs731236_TaqI": 3,
        "rs4588_GC_1": 2,
        "rs2282679_GC_2": 1,
    }


def kidney():
    return {
        "eGFR BL": 90, "ACR BL": 2, "Age (years)": 71, "Sex": 0,
        "BMI": 22, "GPC4 ng/ml": 4, "eGFR FU": 82, "ACR FU": 8, "ZLOG GPC4": 999,
    }


def graft():
    return {
        "egfr3": "65", "ageattx": "42", "sex": "Female", "totalmm": "3",
        "pra": "20", "dcmv": "Positive", "rcmv": "Negative", "egfr12": "69",
        "steroid6": "999", "death": "999",
    }


def cognition():
    return (
        {"mmse_score": 23, "cdr_sum_of_box": 2, "age": 74, "sex": 0, "education": 0},
        {"N_Plasma_NfL": 15, "I_Plasma_GFAP": 90},
        {"cellular_period": 24, "cellular_delta_period": 0},
        {"clinical_progression_yn": 1, "clinical_progression_fu_time": 12, "cellular_period": 999},
    )


class LinkedSourcesTest(unittest.TestCase):
    def test_missing_and_duplicate_keys(self):
        rows = [{"code": None}, {"code": " "}, {"code": " toy "}]
        self.assertEqual(list(linked._index(rows, "code")), ["toy"])
        with self.assertRaisesRegex(ValueError, "Duplicate participant"):
            linked._index(rows + [{"code": "toy"}], "code")

    def test_verify_every_digest_before_parsing(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            expected = {}
            for name in linked.SHA256:
                (folder / name).write_bytes(name.encode())
                expected[name] = sha256(name.encode()).hexdigest()
            with patch.object(linked, "SHA256", expected), patch.object(linked, "_read") as read:
                for name in expected:
                    (folder / name).write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        linked.load(folder)
                    (folder / name).write_bytes(name.encode())
                read.assert_not_called()

    def test_mobility_complete_tests_and_raw_genotypes(self):
        self.assertEqual(
            linked._mobility(mobility()),
            ([31, 15, 6, 420, 72, 1, 25], [1, 2, 3, 2, 1], [30, 14, 7, 407]),
        )
        for field, value in [
            ("6MWT at follow up", -999), ("30s chairstand at follow up", None),
            ("Up and go at baseline", 0), ("Handgrip at follow up", math.inf),
            ("rs4588_GC_1", 4), ("rs7975232_ApaI", None), ("rs731236_TaqI", 1.5),
        ]:
            row = mobility() | {field: value}
            self.assertEqual(linked._complete(linked._mobility, {"toy": row}), [])

    def test_kidney_natural_logs_from_raw_measurements(self):
        self.assertEqual(
            linked._kidney(kidney()),
            ([90, math.log(2), 71, 0, 22], [math.log(4)], [82, math.log(8)]),
        )
        for field in ("ACR BL", "ACR FU", "GPC4 ng/ml"):
            row = kidney() | {field: 0}
            self.assertEqual(linked._complete(linked._kidney, {"toy": row}), [])

    def test_graft_serology_missing_is_distinct_from_negative(self):
        self.assertEqual(linked._graft(graft()), ([65, 42, 1], [3, 20, 1, 0], [69]))
        for field in ("dcmv", "rcmv", "pra", "egfr3", "egfr12"):
            row = graft() | {field: "NA"}
            self.assertEqual(linked._complete(linked._graft, {"toy": row}), [])

    def test_cognition_joins_intersection_by_id_and_uses_only_baseline_inputs(self):
        base, plasma, cells, follow_up = cognition()
        result = linked._complete(
            linked._cognition,
            {"z": base, "a": base, "unmatched": base},
            {"a": plasma, "z": plasma | {"N_Plasma_NfL": 20}},
            {"z": cells, "a": cells},
            {"a": follow_up, "z": follow_up | {"clinical_progression_yn": 0}},
        )
        self.assertEqual(
            result,
            [
                ("a", [23, 2, 74, 0, 0], [24, 0, math.log(15), math.log(90)], [1]),
                ("z", [23, 2, 74, 0, 0], [24, 0, math.log(20), math.log(90)], [0]),
            ],
        )

    def test_cognition_requires_valid_label_duration_and_biomarkers(self):
        for table, field, value in [
            (3, "clinical_progression_fu_time", 0),
            (3, "clinical_progression_fu_time", math.inf),
            (3, "clinical_progression_yn", 2),
            (1, "I_Plasma_GFAP", None),
            (1, "N_Plasma_NfL", -1),
            (0, "cdr_sum_of_box", math.nan),
        ]:
            rows = cognition()
            rows[table][field] = value
            self.assertEqual(linked._complete(linked._cognition, *({"toy": r} for r in rows)), [])


if __name__ == "__main__":
    unittest.main()
