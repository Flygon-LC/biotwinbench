"""Read the pinned Lim et al. PLOS ONE S3 workbook offline.

Usage: python3 scripts/build_muscle_lim.py pone.0286222.s005.xlsx
Output contains rounded arm age and arm means at days 14, 28 and 42.
Aggregate each sheet independently. There is no cross-sheet participant key.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree
from zipfile import ZipFile

SHA256 = "e22dc025aed4ab81961ccad8763bb49097215b4d7d50d232a79dfbb6ce8ee1e8"
COUNTS = {"FOR": 11, "PLA": 9}
# Sheet number, tab name, B1, visit header prefix, output field.
SHEETS = (
    (1, "Demographics", "Age", None, "age"),
    (2, "CSA_Ultrasound", "Immobilized leg", "Day ", "area_cm2"),
    (6, "Strength", "Immob leg Max Torque (N·m)", "D", "torque_nm"),
)


def _means(worksheet, strings, header, prefix):
    def value(cell):
        raw = cell.findtext("{*}v")
        return strings[int(raw)] if cell.get("t") == "s" else raw

    rows = worksheet.findall("{*}sheetData/{*}row")
    if len(rows) != 2 + sum(COUNTS.values()):
        raise ValueError("Unexpected number of rows")
    cells = {c.get("r"): value(c) for row in rows for c in row}
    if (cells.get("A1"), cells.get("B1")) != ("Group", header):
        raise ValueError("Unexpected measurement labels")
    if prefix is not None and [cells.get(col + "2") for col in "BCDE"] != [
        f"{prefix}{day}" for day in (1, 14, 28, 42)
    ]:
        raise ValueError("Unexpected measurement or visit labels")
    by_arm = {arm: [] for arm in COUNTS}
    columns = "B" if prefix is None else "CDE"
    for r in range(3, len(rows) + 1):
        arm = cells.get(f"A{r}")
        if arm not in by_arm:
            raise ValueError("Unknown arm")
        values = [float(cells[f"{col}{r}"]) for col in columns]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Invalid measurement")
        by_arm[arm].append(values)
    if {arm: len(rows) for arm, rows in by_arm.items()} != COUNTS:
        raise ValueError("Unexpected arm counts")
    if prefix is None:
        return {
            arm: round(fmean(row[0] for row in rows)) for arm, rows in by_arm.items()
        }
    return {
        arm: [round(fmean(column), 4) for column in zip(*rows, strict=True)]
        for arm, rows in by_arm.items()
    }


def build(path):
    report = {arm: {"n": n} for arm, n in COUNTS.items()}
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the original Lim et al. S3 workbook")
        stream.seek(0)
        with ZipFile(stream) as xlsx:
            strings = [
                "".join(item.itertext())
                for item in ElementTree.fromstring(xlsx.read("xl/sharedStrings.xml"))
            ]
            book = ElementTree.fromstring(xlsx.read("xl/workbook.xml"))
            tabs = book.findall("{*}sheets/{*}sheet")
            for i, name, header, prefix, field in SHEETS:
                if tabs[i - 1].get("name") != name:
                    raise ValueError(f"Expected sheet {i} to be {name}")
                xml = xlsx.read(f"xl/worksheets/sheet{i}.xml")
                means = _means(ElementTree.fromstring(xml), strings, header, prefix)
                for arm, values in means.items():
                    report[arm][field] = values
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.workbook), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
