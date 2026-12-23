"""Synthetic participant windows, independent of the local research workbook."""

import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import extension_people as people


def participant(age=70, sex=2, **updates):
    row = {"v7age": age, "sex": sex, "v8up_go_av": 9, "v9up_go_av": 8}
    for v, fat in enumerate(("V7ST_FAT", "V8ST_FAT", "V9SBFAT", "V10ST_FAT"), 7):
        row[f"v{v}grip"] = v + 10
        row[f"stleanV{v}"] = 40000 + 1000 * v
        row[fat] = 10000 + 500 * v
    row.update(updates)
    return row


class ExtensionPeopleTest(unittest.TestCase):
    def test_existing_split_uses_original_key_and_first_three_visits_only(self):
        rows = {str(i): participant(60 + i) for i in range(7)}
        groups, overlap = people._select(rows)
        self.assertFalse(overlap)
        self.assertEqual(groups["additional"], [])
        order = sorted(
            rows, key=lambda k: hashlib.sha256(f"v3|{k}".encode()).hexdigest()
        )
        for name, keys in (("development", order[:3]), ("repeat", order[3:])):
            self.assertEqual([r[0] for r in groups[name]], [60 + int(k) for k in keys])
            for age, sex, a, b, c in groups[name]:
                self.assertEqual(
                    (a, b, c), ((17, 47, 13.5), (18, 48, 14), (19, 49, 14.5))
                )

    def test_extra_windows_and_overlap_are_person_level(self):
        rows = {
            "first": participant(V10ST_FAT=None),
            "late": participant(65.5, 1, stleanV7=0),
            "outside": participant(69, v10grip=float("inf"), v9up_go_av=None),
            "gap": participant(stleanV8=None),
            "other_gap": participant(V9SBFAT=float("nan")),
            "pair": participant(v7grip=-1, v10grip=0),
        }
        groups, overlap = people._select(rows)
        self.assertEqual(overlap, {(7, True): 1, (8, True): 1, (7, False): 1})
        self.assertEqual(len(groups["additional"]), 3)
        records = {r[0]: r[1:] for r in groups["additional"]}
        self.assertEqual(records[70], (2, (17, 47, 13.5), (18, 48, 14), (19, 49, 14.5)))
        self.assertEqual(records[69], records[70])
        self.assertEqual(records[69.5], (1, (18, 48, 14), (19, 49, 14.5), (20, 50, 15)))

    def test_invalid_demographics_do_not_silently_change_the_split(self):
        for row in (
            participant(age=None),
            participant(sex=0),
            participant(age=float("inf")),
        ):
            with self.assertRaisesRegex(ValueError, "age or sex"):
                people._select({"a": row})

    def test_pinned_counts_and_source(self):
        name = people.physical.RANCHO
        with (
            patch.object(Path, "read_bytes", return_value=b"stub"),
            patch.object(people.linked, "_read", return_value={}) as read,
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                people.panels(Path("demo"))
            read.assert_not_called()
            with (
                patch.dict(
                    people.physical.SHA256, {name: hashlib.sha256(b"stub").hexdigest()}
                ),
                self.assertRaisesRegex(ValueError, "counts"),
            ):
                people.panels(Path("demo"))
            read.assert_called_once_with(Path("demo") / name, "SubjNo")
