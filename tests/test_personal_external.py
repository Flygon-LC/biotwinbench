"""Synthetic Printes workbook checks. No participant records or downloads."""

import hashlib
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import personal_external as external


def record(person, **changes):
    fields = {"id": person, "age": 67, "HGS1": "9,75", "HGS2": "20,03"} | changes
    return tuple(fields.get(name) for name in external._COLUMNS)


def sheet():
    return [external._COLUMNS, *(record(i) for i in range(1, 73))]


class PersonalExternalTest(unittest.TestCase):
    def test_digest_before_excel_and_local_sheet_selection(self):
        excel = MagicMock()
        book = excel.load_workbook.return_value
        book.sheetnames = ["Other", "Data"]
        book.__getitem__.return_value.values = iter(sheet())
        data = b"synthetic workbook"
        with (
            patch.dict(sys.modules, {"openpyxl": excel}),
            patch.object(Path, "read_bytes", autospec=True, return_value=data) as read,
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                external.load(Path("local"))
            read.assert_called_once_with(Path("local/external.xlsx"))
            excel.load_workbook.assert_not_called()
            with patch.object(external, "SHA256", hashlib.sha256(data).hexdigest()):
                self.assertEqual(len(external.load(Path("local"))), 72)
                book.__getitem__.assert_called_once_with("Data")
                book.close.assert_called_once()
                book.sheetnames = ["Other"]
                with self.assertRaisesRegex(ValueError, "Data sheet"):
                    external.load(Path("local"))
                self.assertEqual(book.close.call_count, 2)

    def test_decimal_comma_original_units_and_source_order(self):
        rows = sheet()
        rows[1] = record(80, age=73, HGS1=12.5, HGS2=14, group=2, Adherence=99)
        rows.append((None,) * len(external._COLUMNS))
        self.assertEqual(
            external._parse(rows),
            [(73.0, 12.5, 14.0)] + [(67.0, 9.75, 20.03)] * 71,
        )

    def test_schema_count_and_identity(self):
        rows = sheet()
        renamed = tuple("HGS1" if name == "HGS2" else name for name in rows[0])
        with self.assertRaisesRegex(ValueError, "headers"):
            external._parse([renamed, *rows[1:]])
        for wrong_length in (rows[:-1], rows + [record(73)]):
            with self.assertRaisesRegex(ValueError, "72"):
                external._parse(wrong_length)
        for bad_id in (None, True, 0, 1.5, " ", 2):
            with self.subTest(bad_id=bad_id), self.assertRaisesRegex(ValueError, "ID"):
                external._parse([rows[0], record(bad_id), *rows[2:]])

    def test_reject_bad_measurements_without_dropping_or_imputing(self):
        for field, values in (
            ("age", [None, 59, 121, math.nan, math.inf]),
            ("HGS1", [False, None, 0, 101, "1,2,3", "one", "NaN", math.inf]),
            ("HGS2", [True, None, -1, "0,00", "1,234", math.nan, -math.inf]),
        ):
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    rows = sheet()
                    rows[1] = record(1, **{field: value})
                    external._parse(rows)
