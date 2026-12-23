"""Offline importer tests using only invented donors and measurements."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts import build_v2_crypt as crypt


def synthetic_rows():
    rows = []
    for variant, strata in crypt.EXPECTED.items():
        for older, (donors, count) in enumerate(strata):
            for i in range(count):
                # Concentrate all extra crypts in donor zero.
                donor = i if i < donors else 0
                rows.append(
                    {
                        "A": f"sample{len(rows)}",
                        "C": f"person{variant}-{older}-{donor}",
                        "D": str(55 if older else 54),
                        "F": variant,
                        "G": "intestinal crypt",
                        "L": str(30 * donor),
                        "N": str(10 + i),
                        "R": str(100 - donor),
                    }
                )
    return rows


def workbook(path):
    strings = []
    records = []
    skip = dict(synthetic_rows()[0], G="polyp crypt")
    for index, row in enumerate([crypt.COLUMNS, skip, *synthetic_rows()], 3):
        cells = []
        for key, value in row.items():
            ref = f"{key}{index}"
            if value.isdigit():
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="s"><v>{len(strings)}</v></c>')
                strings.append(f"<si><t>{value}</t></si>")
        records.append(f'<row r="{index}">{"".join(cells)}</row>')
    ns = crypt.NS[1:-1]
    with ZipFile(path, "w") as book:
        book.writestr(
            "xl/sharedStrings.xml", f'<sst xmlns="{ns}">{"".join(strings)}</sst>'
        )
        book.writestr(
            "xl/worksheets/sheet2.xml",
            f'<worksheet xmlns="{ns}"><sheetData>{"".join(records)}</sheetData></worksheet>',
        )


class CryptTest(unittest.TestCase):
    def test_pinned_import_filter_weighting_boundary_and_privacy(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "synthetic.xlsx"
            workbook(path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                crypt.build(path)
            with patch.object(
                crypt, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                report = crypt.build(path)
        self.assertEqual(set(report), {"train", "test"})
        self.assertEqual(
            report["train"][0],
            {
                "age": 54,
                "sbs": 45,
                "indel": 16.72973,
                "content": 98.5,
                "donors": 4,
                "crypts": 40,
            },
        )
        self.assertEqual(
            [(r["age"], r["donors"], r["crypts"]) for g in report.values() for r in g],
            [(54, 4, 40), (54, 2, 12), (55, 3, 25), (55, 2, 15)],
        )
        self.assertNotIn("person", json.dumps(report))
        self.assertNotIn("sample", json.dumps(report))

    def test_reject_duplicate_crypts_missing_rows_and_inconsistent_donors(self):
        rows = synthetic_rows()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            crypt._aggregate(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "counts"):
            crypt._aggregate(rows[:-1])
        for change in ({"D": "55"}, {"F": crypt.GROUPS[1]}):
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                crypt._aggregate([dict(rows[0], **change), *rows[1:]])

    def test_changing_older_measurements_cannot_modify_train(self):
        rows = synthetic_rows()
        base = crypt._aggregate(rows)
        changed = crypt._aggregate(
            [dict(r, N="400") if int(r["D"]) >= 55 else r for r in reversed(rows)]
        )
        self.assertEqual(changed["train"], base["train"])
        self.assertEqual(changed["test"][0]["indel"], 400)
        self.assertNotEqual(changed["test"], base["test"])
