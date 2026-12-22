"""Checks for the eight age-specific NCHS death rates per period."""

import unittest
from hashlib import sha256

from biotwinbench.simulators.period_rates import YEARS, rates


class TestPeriodRates(unittest.TestCase):
    def test_published_rate_series(self):
        self.assertEqual(YEARS, tuple(range(2019, 2025)))
        cells = []
        for year in YEARS:
            group = rates(year)
            self.assertEqual(list(group), list(range(15, 86, 10)))
            for value in group.values():
                self.assertIs(type(value), float)
                self.assertEqual(value, round(value, 1))
                cells.append(f"{value:.1f}")
        # Two adjacent NCHS releases agree on each of these 48 cells.
        self.assertEqual(sha256(",".join(cells).encode("ascii")).hexdigest(),
                         "aa52fc00e447085ddce5d2711b9d1a12607608254044179098a171bbdbd7d095")

    def test_units_and_footnotes(self):
        self.assertEqual(rates(2019)[25], 128.8)
        self.assertEqual(rates(2020)[85], 15210.9)
        self.assertEqual(rates(2021)[65], 2151.3)
        self.assertEqual(rates(2022)[75], 4708.2)
        self.assertEqual(rates(2023)[55], 899.6)
        # In the 2024 PDF the superscript 2 before each value is a footnote.
        self.assertEqual(rates(2024)[15], 66.9)
        self.assertEqual(rates(2024)[85], 13834.0)

    def test_fresh_dictionary_and_strict_year(self):
        result = rates(2019)
        result.clear()
        self.assertEqual(len(rates(2019)), 8)
        for invalid in (2018, 2025, 2024.0, "2021", True, None, []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rates(invalid)
