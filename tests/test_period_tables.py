"""Verify the offline national series against the printed Table 1 survivor counts."""

import unittest
from datetime import date
from hashlib import sha256
from itertools import pairwise

from biotwinbench.simulators import adult_validation, period_tables

# SHA-256 over the 81 printed integers in age order, separated by commas.
_DIGESTS = {
    2010: "1643ca4593aaa739726a8335d4f746970957778f1be6e45c23106e6af49f75bf",
    2011: "76c0ec1a1d47b41e08d20c98426164d70599fc9618c7cb21e10793975946c8fc",
    2012: "cb163688702b1395b2318c41154a733775dbbff585bfceb144673c51acb83e51",
    2013: "c850c5fd9ea010f644d300410db7feed93883c72ec6aea06a44171bdd9f74af6",
    2014: "3bcaa3de03808ca70d3667aaea82d67691060c3d9ab69e57bd6326b3463ac232",
    2015: "e156407911e49ece2af1f07d78605da2d88ee409221786c50301f314d3422534",
    2016: "5b3b8943ee61046bdbc276ee83386d254f9e502910ef21a96483a5233c12b28f",
    2017: "31c96904e316648fb9ad42cdb19013daccf81801471d37054cd404b8a46e990e",
    2018: "af149b91517f1c5efe0fac23dbdd15ae3eb283649e915d3dce510f410498cde7",
    2019: "f38fecb67daa9a10c68407838b8b2da3dd1a7246f2ef6befe105cdf12e5b1942",
    2020: "ee27c267fe4daf6e2768981943f047e5323fc93b6cae586c69a1a8f490ace654",
    2021: "f26f09b51ff384da0856cb714ea0d3bf9f66f316c749a630777840b9de2fefb1",
    2022: "0e366daa9c55bffea5f8746ab2d28be6d63040b768aaf0180afa7d090b27bf7e",
    2023: "b5ca2ae7a8621230796eeb10aa3f730c9865ee14b9fa9e1d0a148e6e61937832",
    2024: "7de83a4f094ad4d0fd78d6def9776e04b7f0d30a21b8590e057dccfd84db0bbc",
}


class TestPeriodTables(unittest.TestCase):
    def test_pinned_counts_and_conditional_curves(self):
        self.assertEqual(period_tables.YEARS, tuple(_DIGESTS))
        for year, expected in _DIGESTS.items():
            with self.subTest(year=year):
                counts = period_tables._COUNTS[year]
                self.assertEqual(len(counts), 81)
                self.assertTrue(all(type(n) is int and 0 < n < 100000 for n in counts))
                self.assertTrue(all(a > b for a, b in pairwise(counts)))
                digest = sha256(",".join(map(str, counts)).encode("ascii")).hexdigest()
                self.assertEqual(digest, expected)
                curve = period_tables.survival(year)
                self.assertEqual(list(curve), list(range(20, 101)))
                self.assertEqual(curve[20], 1.0)
                self.assertEqual(list(curve.values()), [n / counts[0] for n in counts])

    def test_report_release_lags(self):
        self.assertEqual(tuple(period_tables.RELEASED), period_tables.YEARS)
        releases = {year: date.fromisoformat(text) for year, text in period_tables.RELEASED.items()}
        self.assertTrue(all(issued.year > year for year, issued in releases.items()))
        self.assertEqual(releases[2011], date(2015, 9, 22))
        self.assertEqual(releases[2012], date(2016, 11, 28))
        for year, latest in (
            (2018, 2014),
            (2019, 2015),
            (2020, 2017),
            (2021, 2018),
            (2022, 2018),
            (2023, 2020),
            (2024, 2021),
        ):
            past = [vintage for vintage, issued in releases.items() if issued < date(year, 1, 1)]
            self.assertEqual(past[-5:], list(range(latest - 4, latest + 1)))

    def test_compatible_with_existing_survival_comparison(self):
        self.assertEqual(period_tables.survival(2019), adult_validation.training_survival())
        rows = [{"age": age, "survival": p} for age, p in period_tables.survival(2023).items()]
        self.assertEqual(adult_validation.validation_report(rows)["max_absolute_error"], 0.0)

    def test_new_curve_each_time(self):
        curve = period_tables.survival(2024)
        curve.clear()
        self.assertEqual(period_tables.survival(2024)[80], 58997 / 98950)

    def test_no_interpolation_or_coercion(self):
        for year in (2009, 2025, "2019", 2024.0, True, None, []):
            with self.subTest(year=year), self.assertRaises(ValueError):
                period_tables.survival(year)
