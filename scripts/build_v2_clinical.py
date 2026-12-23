"""Build aggregate four-visit records for the BioTwinBench 2.0 pilot.

See spec/v2_clinical.md for the pinned public inputs and outcome selection.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

if __package__:
    from . import build_lung_change as lung
else:
    import build_lung_change as lung

PBC_SHA256 = "03aca2f2e449c388b14ec130383654a09d91240f85f935ce364d206c8e848aed"
COMET_NAMES = ("fvc_pp", "dlco_pp", "il6", "gdf15")
PBC_NAMES = ("log_bili", "albumin", "log_platelet", "log_protime")


def comet_visits(records):
    """Match the two clinical measures and two blood markers at each named visit."""
    visits = defaultdict(dict)
    times = ("Baseline", "4mo", "8mo", "12mo")
    for _, meta, genes in records:
        key, when = meta["comet_id"], meta["follow-up time"]
        if not key or when not in times or when in visits[key]:
            raise ValueError("Missing, invalid or duplicate COMET visit")
        values = tuple(float(meta.get(k, "nan")) for k in COMET_NAMES[:2])
        markers = dict(zip(lung.GENES, genes, strict=True))
        visits[key][when] = (*values, markers["IL6"], markers["GDF15"])
    return {
        k: tuple(rows[t] for t in times)
        for k, rows in visits.items()
        if all(t in rows and all(map(math.isfinite, rows[t])) for t in times)
    }


def pbc_visits(records):
    """Use exact enrollment and the nearest visit in each disjoint annual window."""
    visits = defaultdict(dict)
    for row in records:
        key, day = row["id"], int(row["day"])
        if not key or day < 0 or day in visits[key]:
            raise ValueError("Missing, invalid or duplicate PBC visit")
        visits[key][day] = row

    complete = {}
    for key, rows in visits.items():
        points = []
        for target in (0, 365, 730, 1095):
            # Break distance ties towards the earlier visit, before reading values.
            day = min(rows, key=lambda d: (abs(d - target), d))
            if abs(day - target) > (120 if target else 0):
                break
            raw = [rows[day][k] for k in ("bili", "albumin", "platelet", "protime")]
            values = [float(v) if v not in ("", "NA") else math.nan for v in raw]
            if not all(math.isfinite(v) and v > 0 for v in values):
                break
            b, a, p, t = values
            points.append((math.log(b), a, math.log(p), math.log(t)))
        if len(points) == 4:
            complete[key] = tuple(points)
    return complete


def split(cohort, records):
    """Split a complete panel by person, using no measured values for ordering."""
    ordered = sorted(
        records, key=lambda k: hashlib.sha256(f"{cohort}:{k}".encode()).digest()
    )
    n = len(ordered) // 2
    return ordered[:n], ordered[n:]


def panel(cohort, names, records):
    """Return train and test E[u u'] in training units. Only visits 1–2 set scales."""
    train, test = split(cohort, records)
    if not train or any(
        len(rows) != 4
        or any(
            len(row) != len(names) or not all(map(math.isfinite, row)) for row in rows
        )
        for rows in records.values()
    ):
        raise ValueError("Expected four complete visits per participant")
    columns = list(zip(*(row for k in train for row in records[k][:2]), strict=True))
    mean = [fmean(col) for col in columns]
    sd = [pstdev(col) for col in columns]
    if any(round(s, 9) == 0 for s in sd):
        raise ValueError("Zero training SD")

    def summary(keys):
        vectors = []
        for k in keys:
            z = [(x - mean[j]) / sd[j] for row in records[k] for j, x in enumerate(row)]
            vectors.append([1.0, *z])
        cols = list(zip(*vectors, strict=True))
        moment = [
            [round(fmean(x * y for x, y in zip(a, b, strict=True)), 9) for b in cols]
            for a in cols
        ]
        return {
            "names": list(names),
            "n": len(keys),
            "moment": moment,
            "mean": [round(m, 9) for m in mean],
            "sd": [round(s, 9) for s in sd],
        }

    return summary(train), summary(test)


def build(comet_dir: Path, pbc_csv: Path):
    matrix = comet_dir / lung.MATRIX
    for path, digest in ((matrix, lung.MATRIX_SHA256), (pbc_csv, PBC_SHA256)):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {path.name}")
    probes = lung.annotation(comet_dir / "GPL15207.txt")
    with gzip.open(matrix, "rt", encoding="latin1") as f:
        records, used = lung.read_matrix(f, probes)
        if used != probes:
            raise ValueError("Missing annotated probe")
        comet = comet_visits(records)
    with pbc_csv.open(newline="", encoding="utf-8") as f:
        pbc = pbc_visits(csv.DictReader(f))
    train, test = {}, {}
    for name, channels, rows in (
        ("comet", COMET_NAMES, comet),
        ("pbc", PBC_NAMES, pbc),
    ):
        train[name], test[name] = panel(name, channels, rows)
    return train, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comet_dir", type=Path)
    parser.add_argument("pbc_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    train, test = build(args.comet_dir, args.pbc_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("test", test)):
        (args.output_dir / f"clinical_{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
