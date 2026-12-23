"""Read pinned, participant-linked inputs locally. See spec/linked_sources.md."""

import csv
import hashlib
import math
from pathlib import Path

SHA256 = {
    "jcfjfh8ybk0.xlsx": "aeb7c8d3946cb738be458de27d15faff11e0c28e064c0adf1c7447ba376efac3",
    "renal.xlsx": "855512d9d7c795760a7d579d63849c1d5e072e1567a4207bc70b0948cfec91e9",
    "chukwu.csv": "6d59654c6afd111b1c25b70276f9070d22e4a8ea9f715f6f6b281d2b691a7f45",
    "p34n2kfwxx0.xlsx": "1b45a2940e6afb80537f447409921c797c7450034df4165f2c33388d71a5f515",
    "p34n2kfwxx1.xlsx": "fcfad324e9b564920d4bd9be04d28638cb92ae0a7427d5cae9b15ee0315899cf",
    "p34n2kfwxx3.xlsx": "ac3057248d605256361e9cf7aa1b18020c9207ae81dc9b92f7084dd78b66c32b",
    "p34n2kfwxx4.xlsx": "f199447f1f8f6ddbc95f4f50255dfa689e0e592c1b7a602617a5b77abb3254aa",
}

VARIANTS = ["rs7975232_ApaI", "rs2228570_FokI", "rs731236_TaqI", "rs4588_GC_1", "rs2282679_GC_2"]
PANELS = {
    "mobility": {
        "clinical": ["grip_kg", "chair_stands", "up_and_go_s", "walk_6min_m", "age", "sex", "bmi"],
        "extra": VARIANTS,
        "targets": ["grip_kg", "chair_stands", "up_and_go_s", "walk_6min_m"],
    },
    "kidney": {
        "clinical": ["egfr", "ln_acr", "age", "sex", "bmi"],
        "extra": ["ln_gpc4"],
        "targets": ["egfr", "ln_acr"],
    },
    "graft": {
        "clinical": ["egfr3", "ageattx", "sex"],
        "extra": ["totalmm", "pra", "dcmv", "rcmv"],
        "targets": ["egfr12"],
    },
    "cognition": {
        "clinical": ["mmse_score", "cdr_sum_of_box", "age", "sex", "education"],
        "extra": ["cellular_period", "cellular_delta_period", "ln_nfl", "ln_gfap"],
        "targets": ["clinical_progression_yn"],
    },
}


def _index(rows, key):
    """Enforce one record per nonblank local identifier before filtering."""
    by_id = {}
    for row in rows:
        raw = row[key]
        if raw is None or not str(raw).strip():
            continue  # Includes the units row of the mobility workbook.
        person = str(raw).strip()
        if person in by_id:
            raise ValueError(f"Duplicate participant in {key} column")
        by_id[person] = row
    return by_id


def _read(path, key):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return _index(csv.DictReader(stream), key)

    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].values
        headers = [name.strip() for name in next(rows)]
        return _index((dict(zip(headers, row, strict=True)) for row in rows), key)
    finally:
        book.close()


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _values(row, *fields):
    return [_number(row[name]) for name in fields]


def _ln(value):
    x = _number(value)
    return math.log(x) if x > 0 else math.nan


def _mobility(row):
    clinical = _values(
        row, "Handgrip at baseline", "30s chair stand at baseline", "Up and go at baseline",
        "6MWT at baseline", "Age at baseline", "Gender", "BMI at baseline",
    )
    extra = _values(row, *VARIANTS)
    targets = _values(
        row, "Handgrip at follow up", "30s chairstand at follow up",
        "Up and go at follow up", "6MWT at follow up",
    )
    if all(x > 0 for x in clinical[:4] + targets) and all(x in (1, 2, 3) for x in extra):
        return clinical, extra, targets


def _kidney(row):
    clinical = [_number(row["eGFR BL"]), _ln(row["ACR BL"]), *_values(row, "Age (years)", "Sex", "BMI")]
    return clinical, [_ln(row["GPC4 ng/ml"])], [_number(row["eGFR FU"]), _ln(row["ACR FU"])]


def _graft(row):
    sex = {"Male": 0.0, "Female": 1.0}
    status = {"Negative": 0.0, "Positive": 1.0}
    clinical = [*_values(row, "egfr3", "ageattx"), sex.get(row["sex"], math.nan)]
    extra = _values(row, "totalmm", "pra") + [status.get(row[k], math.nan) for k in ("dcmv", "rcmv")]
    return clinical, extra, _values(row, "egfr12")


def _cognition(baseline, plasma, cells, follow_up):
    duration = _number(follow_up["clinical_progression_fu_time"])
    outcome = _number(follow_up["clinical_progression_yn"])
    if math.isfinite(duration) and duration > 0 and outcome in (0, 1):
        clinical = _values(baseline, *PANELS["cognition"]["clinical"])
        extra = _values(cells, "cellular_period", "cellular_delta_period")
        extra.extend((_ln(plasma["N_Plasma_NfL"]), _ln(plasma["I_Plasma_GFAP"])))
        return clinical, extra, [outcome]


def _complete(extract, *tables):
    panel = []
    for person in sorted(set.intersection(*(set(table) for table in tables))):
        values = extract(*(table[person] for table in tables))
        if values and all(math.isfinite(x) for group in values for x in group):
            panel.append((person, *values))
    return panel


def load(folder: Path) -> dict[str, list[tuple[str, list[float], list[float], list[float]]]]:
    """Return sorted (local ID, clinical, extra, target) records for each study."""
    for name, expected in SHA256.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return {
        "mobility": _complete(_mobility, _read(folder / "jcfjfh8ybk0.xlsx", "Study code")),
        "kidney": _complete(_kidney, _read(folder / "renal.xlsx", "PAT_ID")),
        "graft": _complete(_graft, _read(folder / "chukwu.csv", "studyno")),
        "cognition": _complete(
            _cognition, *(_read(folder / f"p34n2kfwxx{i}.xlsx", "subject_id") for i in (0, 1, 3, 4))
        ),
    }
