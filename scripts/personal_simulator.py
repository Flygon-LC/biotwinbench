"""Diagnostic projections from two visits. See spec/personal_simulator.md."""

import hashlib
from functools import lru_cache
from math import floor
from pathlib import Path

from biotwinbench.grader import _is_finite_number
from biotwinbench.simulators import aging

from . import build_linked_sources as linked
from . import build_v3_physical as physical

MODES = ("original", "combined")
Visit = tuple[float, float, float]
_END_AGE = 115


def baseline(folder: Path) -> dict[str, tuple[float, object]]:
    """Join visit-7 age and the unmodified sex field by local v3 key."""
    path = folder / physical.RANCHO
    if hashlib.sha256(path.read_bytes()).hexdigest() != physical.SHA256[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return {
        physical._key(person): (linked._number(row["v7age"]), row["sex"])
        for person, row in linked._read(path, "SubjNo").items()
    }


@lru_cache(maxsize=len(MODES))
def _curve(mode: str) -> dict[int, Visit]:
    """Cache only the three synthetic readouts at each birthday."""
    run = aging.simulate(
        feedback=mode, seed=42, arm="original", steps_per_year=12, end_age=_END_AGE
    )
    curve = {}
    for row in run["trajectory"]:
        organs = row["organs"]
        muscle = organs["musculoskeletal"]
        curve[row["age"]] = (
            muscle["grip_strength_kg"],
            muscle["lean_mass_kg"],
            organs["metabolic_hepatic"]["visceral_adiposity"],
        )
    return curve


def _at(curve: dict[int, Visit], age: float) -> Visit:
    year = floor(age)
    if age == year:
        return curve[year]
    return tuple(
        x + (age - year) * (y - x)
        for x, y in zip(curve[year], curve[year + 1], strict=True)
    )


def predict(
    first: Visit, second: Visit, age7: float, sex: object, mode: str = "original"
) -> tuple[Visit, Visit]:
    """Return grip, subtotal lean and subtotal fat in kg at visits 9 and 10.

    The engine has a common curve across sexes. The sex field is retained for
    subgroup diagnostics only. No participant input is cached.
    """
    if mode not in MODES:
        raise ValueError(f"Expected feedback in {MODES}")
    if not _is_finite_number(age7) or not 20 <= age7 <= _END_AGE - 12:
        raise ValueError("Visit-7 age must allow a 12-year simulation from age 20–103")
    for visit in (first, second):
        if (
            not isinstance(visit, (tuple, list))
            or len(visit) != 3
            or not all(_is_finite_number(x) and x > 0 for x in visit)
        ):
            raise ValueError("Expected three positive finite measurements in kg")

    curve = _curve(mode)
    v7, v8 = _at(curve, age7), _at(curve, age7 + 4)
    # Each observed visit supplies an independent kg scale for each readout.
    scales = tuple(
        (x / a + y / b) / 2 for x, y, a, b in zip(first, second, v7, v8, strict=True)
    )

    def project(age: float) -> Visit:
        return tuple(
            scale * value for scale, value in zip(scales, _at(curve, age), strict=True)
        )

    return project(age7 + 8), project(age7 + 12)
