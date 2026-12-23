"""Read the local RESILIENT workbook. See spec/linked_walk.md."""

import hashlib
import math
from pathlib import Path

SHA256 = {
    "walk.xlsx": "affedaea8fbfbb3fa5b8ad1fc0f752f5137de46dbeb3383b5773e6a21ea67ea2",
}
PANELS = {
    "walk": {
        "clinical": [
            "walk_6min_ft",
            "recovery_hr_bpm",
            "age",
            "sex",
            "bmi",
            "rest_hr_bpm",
            "end_hr_bpm",
        ],
        "extra": ["ln_creatinine", "ln_glucose"],
        "targets": ["walk_6min_ft", "recovery_hr_bpm"],
    },
}

_VISITS = ("Baseline", "3-Month Follow-Up")
_DISTANCE = "Total distance at 6 minutes"
_RECOVERY = "Recovery HR (5 Minutes Post Exercise)"
_VALID = "6MWT Validity: (choice=Test was valid)"
_BASE = ("BMI", "Resting HR", "End of Test HR (Immediately Post Exercise)")
_LABS = ("Creatinine results", "Glucose results")


def _records(rows):
    """Select fields by header, ignoring unrelated repeated labels in the workbook."""
    headers = [str(name).strip() for name in next(rows)]
    fields = (
        "Record ID",
        "Event Name",
        _VALID,
        _DISTANCE,
        _RECOVERY,
        "If not, list age.",
        "Sex",
        *_BASE,
        *_LABS,
    )
    if any(headers.count(name) != 1 for name in fields):
        raise ValueError("Expected exactly one column per RESILIENT field")
    indices = {name: headers.index(name) for name in fields}
    for row in rows:
        yield {name: row[i] for name, i in indices.items()}


def _positive(row, *fields):
    try:
        values = [float(row[name]) for name in fields]
    except (TypeError, ValueError):
        return None
    return values if all(math.isfinite(x) and x > 0 for x in values) else None


def _walk(records):
    visits = {label: {} for label in _VISITS}
    for row in records:
        label = row["Event Name"]
        if label not in visits:
            continue
        person = str(row["Record ID"] or "").strip()
        if not person:
            continue
        if person in visits[label]:
            raise ValueError(f"Duplicate participant at {label}")
        visits[label][person] = row

    before, after = (visits[label] for label in _VISITS)
    panel = []
    for person in sorted(before.keys() & after.keys()):
        base, later = before[person], after[person]
        if base[_VALID] != "Checked" or later[_VALID] != "Checked":
            continue
        initial = _positive(base, _DISTANCE, _RECOVERY, "If not, list age.")
        sex = {"Male": 0.0, "Female": 1.0}.get(base["Sex"])
        physiology = _positive(base, *_BASE)
        labs = _positive(base, *_LABS)
        targets = _positive(later, _DISTANCE, _RECOVERY)
        if initial and sex is not None and physiology and labs and targets:
            clinical = [*initial, sex, *physiology]
            panel.append((person, clinical, [math.log(x) for x in labs], targets))
    return panel


def load(
    folder: Path,
) -> dict[str, list[tuple[str, list[float], list[float], list[float]]]]:
    """Return local IDs, baseline inputs and paired three-month outcomes."""
    path = folder / "walk.xlsx"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")

    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return {"walk": _walk(_records(book.worksheets[0].values))}
    finally:
        book.close()
