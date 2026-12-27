"""Select pairs from public laboratory tables. No IDs leave the loaders."""

import csv
import re
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from studies.telomere.metabolism.stanford import FILES as IPO
from studies.telomere.tissues.sources import verify

BASE = "https://wwwn.cdc.gov/nchs/data/nhanes3/"
FILES = {
    "lab.dat": (
        BASE + "1a/lab.dat",
        "b87ae166c02e4907b08b7a52a1c01122b4173ec2970b891b624f43cedc038e48",
    ),
    "labse.dat": (
        BASE + "3a/labse.dat",
        "29f9fc2c63d3191fae86dea8429092cf202a9cf60ba7046b9513440f8841c2fe",
    ),
}


def number(line, a, b):
    s = line[a - 1 : b].strip()
    if not s or s == "." or s == "8" * (b - a + 1) and b - a >= 2:
        return np.nan
    return float(s)


def nhanes(folder, download=False):
    path = verify(folder, download, FILES)
    repeat = {}
    with (path / "labse.dat").open() as stream:
        for r in stream:
            i = int(r[:5])
            if i in repeat:
                raise ValueError("Repeat duplicate")
            repeat[i] = [
                number(r, a, b) for a, b in [(9, 10), (28, 32), (590, 593), (595, 599)]
            ]
    data = []
    with (path / "lab.dat").open() as stream:
        for r in stream:
            i = int(r[:5])
            if i not in repeat:
                continue
            days, fast2, h2, g2 = repeat.pop(i)
            age, fast, h, g, tc, tg, hdl, serum = [
                number(r, a, b)
                for a, b in [
                    (1236, 1239),
                    (1263, 1267),
                    (1861, 1864),
                    (1866, 1870),
                    (1598, 1600),
                    (1606, 1609),
                    (1622, 1624),
                    (1758, 1760),
                ]
            ]
            vals = np.array([h, g, tg, tc, hdl, h2, g2])
            if not (
                240 <= age <= 1200
                and 1 <= days <= 52
                and np.isfinite(vals).all()
                and min(vals) > 0
            ):
                continue
            data.append(
                [
                    np.log(h),
                    np.log(g),
                    np.log(tg),
                    np.log(tc / hdl),
                    days,
                    np.log(serum) if serum > 0 else np.nan,
                    np.log(h2),
                    np.log(g2),
                    age / 12,
                    int(8 <= fast <= 24 and 8 <= fast2 <= 24),
                    int(r[39]),
                ]
            )
    if repeat:
        raise ValueError("Unmatched repeat")
    x = np.array(data)
    return [x[x[:, -1] == k, :-1] for k in (1, 2)]


def stanford(folder, download=False):
    root = verify(folder, download, IPO)
    page = (root / "visit").read_text()
    headers = re.findall(r"<th>(.*?)</th>", page)
    visits = {}
    for row in re.findall(r"<tr>(.*?)</tr>", page)[1:]:
        m = dict(zip(headers, re.findall(r"<td>(.*?)</td>", row), strict=True))
        if m["VisitID"] in visits:
            raise ValueError("Duplicate visit")
        visits[m["VisitID"]] = m
    with (root / "clinical.txt").open() as f:
        tab = list(csv.DictReader(f, delimiter="\t"))
    counts = Counter(r["VisitID"] for r in tab)
    rows = defaultdict(dict)
    owners, labels = {}, {}
    for record in tab:
        v = record["VisitID"]
        if counts[v] != 1 or v not in visits:
            continue
        meta = visits[v]
        a, b = meta["SubjectID"], record["SubjectID"]
        if owners.setdefault(a, b) != b or labels.setdefault(b, a) != a:
            raise ValueError("Ambiguous mapping")
        if record["CL4"] != "Healthy" or meta["Event"] != "Healthy":
            continue

        def read(k, r=record):
            try:
                x = float(r[k])
            except ValueError:
                return np.nan
            return x if x > 0 and np.isfinite(x) else np.nan

        row = [read(k) for k in ("A1C", "GLU", "TGL", "CHOL", "HDL")]
        if not np.isfinite(row[:2]).all():
            continue
        day = int(meta["CollectionDate"])
        if day in rows[a]:
            raise ValueError("Duplicate reading")
        rows[a][day] = row
    pairs = []
    for events in rows.values():
        options = [
            (abs(j - i - 90), i, j)
            for i, j in combinations(sorted(events), 2)
            if 60 <= j - i <= 210 and np.isfinite(events[i]).all()
        ]
        if not options:
            continue
        _, i, j = min(options)
        h, g, t, c, l = events[i]
        pairs.append([*np.log([h, g, t, c / l]), j - i, np.nan, *np.log(events[j][:2])])
    return np.array(pairs)


def ukraine(path, panel):
    import xlrd

    book = xlrd.open_workbook(path, on_demand=True)
    try:
        sh = book.sheet_by_index(0)
        if list(map(str.strip, sh.row_values(0)[4:6])) != ["FPG", "FPG F"]:
            raise ValueError("Unexpected columns")
        rows = [
            j
            for j in range(1, sh.nrows)
            if all(
                sh.cell_type(j, k) == xlrd.XL_CELL_NUMBER and sh.cell_value(j, k) > 0
                for i in (41, 12, 10, 14, 8, 24, 26)
                for k in (i, i + 1)
            )
        ]
        vals = np.array(
            [
                [sh.cell_value(j, i) or np.nan for i in (4, 5, 12, 13, 41, 42)]
                for j in rows
            ],
            float,
        )
    finally:
        book.release_resources()
    x, y = panel
    np.testing.assert_allclose(
        np.log(vals[:, 2:]), np.c_[x[:, 1], y[:, 1], x[:, 0], y[:, 0]]
    )
    keep = np.isfinite(vals[:, :2]).all(1) & (vals[:, :2] > 0).all(1)
    if keep.sum() != 28:
        raise ValueError("Eligible glucose count changed")
    x, y, vals = x[keep], y[keep], vals[keep]
    return np.c_[
        x[:, 1],
        np.log(vals[:, 0] * 18.018),
        x[:, 2] + np.log(88.57),
        x[:, 3],
        np.full(len(x), 90),
        np.full(len(x), np.nan),
        y[:, 1],
        np.log(vals[:, 1] * 18.018),
    ]
