"""Read Dreyer's grip follow-ups locally. See spec/visit_external.md."""

import csv
import hashlib
import math
from io import StringIO
from pathlib import Path

SHA256 = "4b075809759c63de1af54e9ac5a9da1dce3662c2cb8afa41fd7fb1defa88dc59"


def records(folder: Path) -> list[tuple[float, float, float, float]]:
    """Return age in years and baseline, 6- and 18-month grip in source units."""
    data = (folder / "HS_dataset.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("SHA-256 mismatch for HS_dataset.csv")

    rows = csv.reader(StringIO(data.decode("ascii")), delimiter=";")
    header = next(rows, [])
    if header[:7] != ["AGE", "GENDER", "EICHNER", "BHS", "PHS", "HS6M", "HS18M"]:
        raise ValueError("Unexpected Dreyer columns")
    complete = []
    missing = 0
    for row in rows:
        if not any(row):
            continue
        if len(row) != len(header):
            raise ValueError("Incomplete Dreyer row")
        age, baseline = float(row[0]), float(row[3])
        if not 80 <= age < 90 or not math.isfinite(baseline) or baseline < 0:
            raise ValueError("Invalid Dreyer baseline")
        if row[5:7] == [".", "."]:
            missing += 1
            continue
        six, eighteen = float(row[5]), float(row[6])
        if not all(math.isfinite(x) and x >= 0 for x in (six, eighteen)):
            raise ValueError("Invalid Dreyer follow-up")
        complete.append((age, baseline, six, eighteen))
    if len(complete) != 55 or missing != 5:
        raise ValueError("Expected 55 complete and 5 incomplete Dreyer histories")
    return complete
