"""Annual U.S. all-cause death rates per 100,000 in eight age groups.

NCHS Data Briefs 427, 492 and 548, data tables for Figure 3. See
spec/period_rates.md for the source dates, denominators and cross-checks.
"""

# Decade groups 15–24 through 75–84, then the open interval 85 and older.
_RATES = {
    2019: (69.7, 128.8, 199.2, 392.4, 883.3, 1764.6, 4308.3, 13228.6),
    2020: (84.2, 159.5, 248.0, 473.5, 1038.9, 2072.3, 4997.0, 15210.9),
    2021: (88.9, 180.8, 287.9, 531.0, 1117.1, 2151.3, 5119.4, 15743.3),
    2022: (79.5, 163.4, 255.4, 453.3, 992.1, 1978.7, 4708.2, 14389.6),
    2023: (76.8, 148.1, 237.3, 411.8, 899.6, 1809.6, 4345.5, 14285.8),
    2024: (66.9, 124.5, 213.9, 386.9, 859.8, 1772.9, 4264.0, 13834.0),
}
YEARS = tuple(sorted(_RATES))


def rates(year: int) -> dict[int, float]:
    """Map each lower age endpoint to its published rate per 100,000 people."""
    if type(year) is not int or year not in _RATES:
        raise ValueError(f"Expected a rate year in {YEARS}")
    return dict(zip(range(15, 86, 10), _RATES[year], strict=True))
