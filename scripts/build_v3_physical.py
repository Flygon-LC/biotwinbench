"""Build local longitudinal panels from the workbooks in spec/v3_physical.md."""

import hashlib
import math
from pathlib import Path

from . import build_linked_sources as linked

RANCHO = "DIB4.xlsx"
KOSOVO = "jcfjfh8ybk0.xlsx"
SHA256 = {
    RANCHO: "0a5f575409b6637e9c4128d4e7e3f7400a23db67587ef3040d316372e9c8d194",
    KOSOVO: linked.SHA256[KOSOVO],
}
SUBTOTAL_FAT = ("V7ST_FAT", "V8ST_FAT", "V9SBFAT", "V10ST_FAT")
Panel = dict[str, tuple[tuple[float, ...], ...]]


def _key(person: str) -> str:
    return hashlib.sha256(f"v3|{person}".encode()).hexdigest()


def _positive(visits):
    return all(math.isfinite(x) and x > 0 for visit in visits for x in visit)


def _rancho(rows) -> tuple[Panel, Panel]:
    trajectory, mobility = {}, {}
    for person, row in rows.items():
        key = _key(person)
        visits = [
            linked._values(row, f"v{v}grip", f"stleanV{v}", fat)
            for v, fat in enumerate(SUBTOTAL_FAT, start=7)
        ]
        if _positive(visits):
            trajectory[key] = tuple(
                (g, lean / 1000, fat / 1000) for g, lean, fat in visits
            )
            continue  # Both halves of the trajectory panel are excluded from mobility.
        pair = [linked._values(row, f"v{v}grip", f"v{v}up_go_av") for v in (8, 9)]
        if _positive(pair):
            mobility[key] = tuple((g, math.log(seconds)) for g, seconds in pair)
    return trajectory, mobility


def _kosovo(rows) -> Panel:
    """Use the linked benchmark's full eligibility rule, then retain only two measures."""
    return {
        _key(f"kosovo|{person}"): tuple(
            (v[0], math.log(v[2])) for v in (baseline, follow_up)
        )
        for person, baseline, _, follow_up in linked._complete(linked._mobility, rows)
    }


def build(folder: Path) -> dict[str, tuple[Panel, Panel]]:
    """Return development and test visits by local pseudonym. Keep both panels private."""
    for name, expected in SHA256.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    trajectory, mobility = _rancho(linked._read(folder / RANCHO, "SubjNo"))
    kosovo = _kosovo(linked._read(folder / KOSOVO, "Study code"))
    ordered = sorted(trajectory.items())
    midpoint = len(ordered) // 2
    return {
        "trajectory": (dict(ordered[:midpoint]), dict(ordered[midpoint:])),
        "mobility": (kosovo, mobility),
    }
