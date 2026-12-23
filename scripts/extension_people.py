"""Prepare local three-visit records for the simulator check in spec/extension_people.md."""

import hashlib
import math
from collections import Counter
from pathlib import Path

from . import build_linked_sources as linked
from . import build_v3_physical as physical

Visit = tuple[float, float, float]
Record = tuple[float, float, Visit, Visit, Visit]


def _record(row, start, visits) -> Record:
    age, sex = linked._values(row, "v7age", "sex")
    if not math.isfinite(age) or age <= 0 or sex not in (1, 2):
        raise ValueError("Invalid baseline age or sex code")
    # The workbook contains only visit-7 age. This offset is nominal.
    first, second, third = visits
    return age + 4 * (start - 7), sex, first, second, third


def _select(rows):
    trajectory, mobility = physical._rancho(rows)
    complete = []
    additional = []
    # Count by first wave and participation in the previous Mobility test.
    overlap = Counter()
    for key, row in sorted((physical._key(k), row) for k, row in rows.items()):
        if key in trajectory:
            complete.append(_record(row, 7, trajectory[key][:3]))
            continue
        visits = [
            linked._values(row, f"v{v}grip", f"stleanV{v}", fat)
            for v, fat in enumerate(physical.SUBTOTAL_FAT, start=7)
        ]
        for offset in (0, 1):
            window = visits[offset : offset + 3]
            if physical._positive(window):
                start = 7 + offset
                kg = [(grip, lean / 1000, fat / 1000) for grip, lean, fat in window]
                additional.append(_record(row, start, kg))
                overlap[start, key in mobility] += 1
                break
    midpoint = len(complete) // 2
    return {
        "development": complete[:midpoint],
        "repeat": complete[midpoint:],
        "additional": additional,
    }, overlap


def panels(folder: Path) -> dict[str, list[Record]]:
    """Return age, original sex code, two early visits and next visit in kg. Keep local."""
    path = folder / physical.RANCHO
    if hashlib.sha256(path.read_bytes()).hexdigest() != physical.SHA256[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    groups, overlap = _select(linked._read(path, "SubjNo"))
    sizes = {name: len(group) for name, group in groups.items()}
    if sizes != {"development": 160, "repeat": 161, "additional": 224} or overlap != {
        (7, True): 213,
        (7, False): 3,
        (8, True): 8,
    }:
        raise ValueError("Unexpected participant counts or Mobility overlap")
    return groups
