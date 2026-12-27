"""Rebuild donor groups locally from pinned publications, without exporting any rows."""

import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

from studies.telomere.hayflick import sources as h

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9643452.1/41467_2022_34268_MOESM10_ESM.xlsx"
DIGEST = "f32ace7737a8e7b8a0fb1f6ec5e4f8c5e23cd6f06ac1cf3a7596c3e5c35075ba"


def cache(folder, download=False):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Keep inputs outside checkout")
    h.verify_cache(root, download)
    path = root / "moesm10.xlsx"
    if path.is_symlink():
        raise ValueError("No symlinks")
    if download and not path.exists():
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            tmp = Path(out.name)
        try:
            with urlopen(URL, timeout=120) as f:
                tmp.write_bytes(f.read(500000))
            if h.digest(tmp) != DIGEST:
                raise ValueError("Workbook digest mismatch")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    if h.digest(path) != DIGEST:
        raise ValueError("Workbook digest mismatch")
    return root


def paths(groups):
    rows = []
    for key, values in sorted(groups.items()):
        if len(values) < 3:
            continue
        a = np.array(sorted(values), float)
        if not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError("Nonfinite or duplicate visit")
        rows.append((key[0], a))
    return rows


def joined(root):
    wb = load_workbook(root / "moesm10.xlsx", read_only=True, data_only=True)
    try:
        src = list(wb["Fig4e,SF12,SF13"].values)
        dst = list(wb["Fig1d,SF1"].values)
    finally:
        wb.close()
    if (
        src[0][21] != dst[0][-1]
        or dst[0][-1] != "median_PMDsoloWCGW"
        or dst[0][:4] != ("Coriell_ID", "Subculture", "Total_PDL", "Days_in_culture")
        or len(src) != 129
        or len(dst) != 183
    ):
        raise ValueError("Workbook changed")
    by_key = defaultdict(list)
    with (root / "sturm.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            by_key[r["basename"], r["Unique_variable_name_new"]].append(r)
    original, derived, strict, end = (defaultdict(list) for _ in range(4))
    excluded = set()
    discrepancy = []
    for r in src[1:]:
        (row,) = by_key[r[1], r[15]]
        if r[3] != row["Cell_line_new"]:
            raise ValueError("Line mismatch")
        key = (r[3], r[12], r[13], r[14])
        d, p = map(float, (row["Days_Grown"], row["Population_Doublings_DI"]))
        dt, dp = abs(d - r[6]), abs(p - r[11])
        discrepancy.append([dt, dp])
        if r[14] != "Control":
            continue
        if dt > 1 or dp > 1:
            excluded.add(key)
        y = np.log(float(row["Telomere_Length"]))
        original[key].append([d, p, r[21], y])
        derived[key].append([r[6], r[11], r[21], y])
    for k in set(original) - excluded:
        strict[k] = derived[k]
    for r in dst[1:]:
        if r[1] not in (None, "NA"):
            end[r[0], r[1]].append([r[3], r[2], r[6]])
    if len({r[1] for r in src[1:]}) != 128 or len({r[4] for r in dst[1:]}) != 182:
        raise ValueError("Repeated array")
    out = paths(derived), paths(end), paths(original), paths(strict)
    if [(len({k for k, _ in x}), len(x)) for x in out[:3]] != [
        (6, 10),
        (7, 16),
        (6, 10),
    ]:
        raise ValueError("Check groups")
    return out, np.max(discrepancy, axis=0).tolist()


def korean(root):
    _, kr, cz = h.read(root)
    rows = h.docx_table_rows(root / "lee_s1.docx")
    all_visits, paired = [], []
    for i, item in enumerate(kr):
        days, counts = rows[2 * i + 1 : 2 * i + 3]
        if any(bool(t) != bool(d) for t, d in zip(days[2:], counts[2:], strict=True)):
            raise ValueError("Unpaired time and division")
        dates = {
            j: (float(t), float(d))
            for j, (t, d) in enumerate(zip(days[2:], counts[2:], strict=True), 1)
            if t and j != 2
        }
        measured = []
        for day, p, d, y, _ in item["points"]:
            if (day, d) != dates[p]:
                raise ValueError("Visit mismatch")
            measured.append([day, d, np.log(y)])
        all_visits.append((i, np.array(list(dates.values()))))
        paired.append((i, np.array(measured)))
    return all_visits, paired, cz
