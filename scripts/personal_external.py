"""Load the local Printes grip pairs for the check in spec/personal_external.md."""

import hashlib
import math
import re
from contextlib import closing
from io import BytesIO
from pathlib import Path

SHA256 = "97b570acc53f03142e84d0cd421d48958d9dac6f044fac365f1c75680f3abe32"
_COLUMNS = (
    "id", "group", "age", "sex", "Education", "Perception. Health", "Problems Health",
    "CPF ", "MEEM _Points.", "Adherence", "SBP1", "SBP2", "DBP1", "DBP2", "RHR1",
    "RHR2", "HGS1", "HGS2", "CS1", "CS2", "6MWT1", "6MWT2", "Flexibility 1",
    "Flexibility 2", "Balance1", "Balance2",
)


def _grip(value) -> float:
    # The original workbook stores grip as decimal-comma text.
    if isinstance(value, str) and re.fullmatch(r"[0-9]+,[0-9]{2}", value):
        value = float(value.replace(",", "."))
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 100:
        raise ValueError("Invalid handgrip in Printes workbook")
    return float(value)


def _parse(rows) -> list[tuple[float, float, float]]:
    rows = iter(rows)
    if next(rows, None) != _COLUMNS:
        raise ValueError("Unexpected Printes Data headers")

    seen = set()
    pairs = []
    for cells in rows:
        if all(value is None for value in cells):
            continue  # Excel formatting extends past the last record.
        row = dict(zip(_COLUMNS, cells, strict=True))
        person = row["id"]
        if type(person) is not int or person <= 0:
            raise ValueError("Invalid Printes participant ID")
        if person in seen:
            raise ValueError("Duplicate Printes participant ID")
        seen.add(person)
        age = row["age"]
        if type(age) not in (int, float) or not 60 <= age <= 120:
            raise ValueError("Invalid age in Printes workbook")
        pairs.append((float(age), _grip(row["HGS1"]), _grip(row["HGS2"])))
    if len(pairs) != 72:
        raise ValueError("Expected 72 paired Printes participants")
    return pairs


def load(folder: Path) -> list[tuple[float, float, float]]:
    """Return (age in years, baseline grip, 24-week grip) in workbook order, in kgf."""
    data = (folder / "external.xlsx").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("SHA-256 mismatch for external.xlsx")

    import openpyxl

    with closing(openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=True)) as book:
        if "Data" not in book.sheetnames:
            raise ValueError("Expected Printes Data sheet")
        return _parse(book["Data"].values)
