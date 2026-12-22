"""US population reference stature and a separate survey comparison.

CDC/NCHS developed the underlying data, available free at www.cdc.gov.
Use here implies no endorsement by CDC, ATSDR, HHS or the US government.
These aggregate medians do not predict an individual's growth.
Data provenance and limitations are documented in spec/growth.md.
"""

from bisect import bisect_left
from csv import DictReader
from functools import cache
from hashlib import sha256
from importlib.resources import files
from math import sqrt
from statistics import fmean

_CHART = "childhood_stature.csv"
_HOLDOUT = "childhood_stature_holdout.csv"
_DIGESTS = {
    _CHART: "26ed1fbdef6340a887d341556aebd749a8b0bf0dc6f7df3b209e384871beea05",
    _HOLDOUT: "7be7dee0d629ffca4c6ae328748ccfdcbc2ce3af1a4b53a3f6ffcd107c7fc624",
}
_SEXES = ("male", "female")


@cache
def _table(name):
    # Normalize checkout line endings before comparing to the pinned extract.
    text = files("biotwinbench.challenge.data").joinpath(name).read_text(encoding="ascii")
    if sha256(text.encode("ascii")).hexdigest() != _DIGESTS[name]:
        raise ValueError(f"Unexpected stature data in {name}")
    rows = list(DictReader(text.splitlines()))
    key = "age_months" if name == _CHART else "age_years"
    ages = tuple(float(row[key]) for row in rows)
    return ages, {sex: tuple(float(row[sex]) for row in rows) for sex in _SEXES}


def reference_growth(age_years: float, sex: str) -> dict:
    """Interpolate CDC 2000 median standing height in cm for ages 2–20 inclusive."""
    if not isinstance(age_years, (int, float)) or not 2 <= age_years <= 20:
        raise ValueError("Expected age in years between 2 and 20 inclusive")
    if sex not in _SEXES:
        raise ValueError("Expected CDC chart sex 'male' or 'female'")
    months, curves = _table(_CHART)
    heights = curves[sex]
    age = 12 * float(age_years)
    i = bisect_left(months, age)
    if months[i] == age:
        height = heights[i]
    else:
        fraction = (age - months[i - 1]) / (months[i] - months[i - 1])
        height = heights[i - 1] + fraction * (heights[i] - heights[i - 1])
    return {"age_years": float(age_years), "sex": sex, "stature_cm": height}


def _metrics(errors):
    return {
        "n": len(errors),
        "mae_cm": fmean(map(abs, errors)),
        "rmse_cm": sqrt(fmean(e * e for e in errors)),
        "bias_cm": fmean(errors),
        "max_abs_error_cm": max(map(abs, errors)),
    }


def validation_report() -> dict:
    """Compare the fixed chart to NHANES 2015–18 age-bin medians, equally weighted."""
    ages, observations = _table(_HOLDOUT)
    errors = {}
    for sex in _SEXES:
        # NHANES bins record completed years. Approximate each bin by its midpoint.
        errors[sex] = [
            reference_growth(age + 0.5, sex)["stature_cm"] - height
            for age, height in zip(ages, observations[sex], strict=True)
        ]
    return {
        "reference": "CDC 2000 stature-for-age P50",
        "holdout": "NHANES 2015–2018, NCHS Series 3 No. 46, Table 7",
        "scope": "US population medians by sex and age, chart minus survey at bin midpoints",
        "overall": _metrics([e for group in errors.values() for e in group]),
        "by_sex": {sex: _metrics(group) for sex, group in errors.items()},
    }
