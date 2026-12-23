"""Check the external grip reader using invented data only."""

import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import visit_external

HEADER = "AGE;GENDER;EICHNER;BHS;PHS;HS6M;HS18M;OTHER;;"
ROW = "82;0;C2;10.1;77;11.2;12.3;98;;"
MISSING = "83;1;B3;9;66;.;.;97;;"


def read(rows, *, pinned=True):
    data = "\r\n".join(rows).encode("ascii")
    with patch.object(Path, "read_bytes", autospec=True, return_value=data) as source:
        if not pinned:
            return visit_external.records(Path("local"))
        with patch.object(visit_external, "SHA256", hashlib.sha256(data).hexdigest()):
            result = visit_external.records(Path("local"))
        source.assert_called_once_with(Path("local/HS_dataset.csv"))
        return result


class VisitExternalTest(unittest.TestCase):
    def test_check_bytes_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read(["not a CSV"], pinned=False)

    def test_history_order_and_missing_visits(self):
        first = "81;1;B3;8;90;9;10;11;;"
        rows = [HEADER, first, MISSING, ";" * 9] + [ROW] * 54 + [MISSING] * 4
        self.assertEqual(
            read(rows), [(81.0, 8.0, 9.0, 10.0)] + [(82.0, 10.1, 11.2, 12.3)] * 54
        )

    def test_unexpected_structure_or_measurements(self):
        for changed in (
            ROW[:-1],
            ROW.replace("82", "79"),
            ROW.replace("10.1", "NaN"),
            ROW.replace("11.2", "."),
            ROW.replace("12.3", "inf"),
            ROW.replace("12.3", "-1"),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                read([HEADER, changed] + [ROW] * 54 + [MISSING] * 5)
        with self.assertRaisesRegex(ValueError, "columns"):
            read([HEADER.replace("BHS", "unexpected")])
        for a, b in ((54, 5), (55, 4), (56, 5)):
            with self.assertRaisesRegex(ValueError, "55 complete"):
                read([HEADER] + [ROW] * a + [MISSING] * b)
