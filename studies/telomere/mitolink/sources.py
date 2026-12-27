"""Read two public fibroblast studies. Retain rows in memory and report aggregate checks."""

import csv
import os
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

FILES = {
    "FRDA.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4462004.1/PMC4462004.1.pdf",
        "5ad7683db26275a2333cbb1bb5ce16c72fe26ee6e2b5d8ed39a4c97309f7cce7",
    ),
    "bonab.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC1435883.1/PMC1435883.1.xml",
        "178aa8e3923a6ab449fd7554a97332d2b22a1ef7704a24eb45868e86069a9a0d",
    ),
    "sturm.csv": (
        "https://ndownloader.figshare.com/files/33207965",
        "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949",
    ),
    "pone.0073756.s004.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC3781104.1/pone.0073756.s004.pdf",
        "df3c319743b6f84d04cd75d71788469cb529a01bca9e612c428c3b388d13e255",
    ),
}


def cache(folder, download=False):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Keep data outside the checkout")
    if download:
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Private cache required")
    for filename, (url, pin) in FILES.items():
        path = root / filename
        if path.is_symlink():
            raise ValueError("Cache symlink")
        if download and not path.exists():
            with NamedTemporaryFile(dir=root, delete=False) as f:
                tmp = Path(f.name)
            try:
                with urlopen(url, timeout=90) as stream:
                    data = stream.read(4000000)
                if sha256(data).hexdigest() != pin:
                    raise ValueError("Download changed")
                tmp.write_bytes(data)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("Source changed")
    return root


def sturm(root, standard=False, stamps=False):
    calendar = defaultdict(dict)
    groups = defaultdict(lambda: defaultdict(list))
    with (root / "sturm.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["Cell_Line"] in ("HEK293", "") or row["Treatment"] not in (
                "Control_3",
                "Control_21",
            ):
                continue
            if standard and row["Treatment"] != "Control_21":
                continue
            vals = [
                row[k]
                for k in ("Population_Doublings_DI", "Telomere_Length", "Copy_Number")
            ]
            if any(t in ("", "NA", "NaN") for t in vals):
                continue
            d, l, c = map(float, vals)
            key = tuple(
                row[k]
                for k in ("Cell_Line", "Study_Part", "Treatment", "Replicate_Line")
            )
            age = float(row["Days_Grown"])
            groups[key][age].append([d, np.log(l), np.log(c)])
            if stamps:
                value = datetime.strptime(row["Date_Time_of_Passage"], "%m/%d/%y %H:%M")
                calendar[key][age] = max(value, calendar[key].get(age, value))
    if stamps:
        return [
            np.asarray([t for _, t in sorted(v.items())])
            for _, v in sorted(calendar.items())
        ]
    return [
        (k[0], np.asarray([[a, *np.mean(b, axis=0)] for a, b in sorted(v.items())]))
        for k, v in sorted(groups.items())
    ]


# Pages A/B/C. Axes are printed separately for every donor.
RANGES = [
    [(-4, 16), (-10, 25), (-5, 20), (-5, 20)],
    [(-0.8, 1.2), (-1, 1.2), (-1.2, 1), (-0.4, 1)],
    [(0.5, 2.5)] * 4,
]
COLORS = [0.31, 0.753, 0.608, 0.502, 0.294]


def markers(q, series):
    if series < 3:
        a, b, c, d = q["rect"]
        yield (a + c) / 2, (b + d) / 2
        return
    # Each cross or star is made of two or three segments in a shared path.
    parts = q["items"]
    step = series - 1
    if len(parts) % step:
        raise ValueError("Incomplete symbol")
    for i in range(0, len(parts), step):
        _, a, b = parts[i]
        if max(abs(a.x - b.x), abs(a.y - b.y)) > 6:
            raise ValueError("Invalid marker")
        yield (a.x + b.x) / 2, (a.y + b.y) / 2


def read_page(page):
    paths = page.get_drawings()
    grids = [
        i
        for i, a in enumerate(paths)
        if a["type"] == "s"
        and a["rect"].width > 120
        and a["rect"].height > 90
        and a["color"][0] > 0.51
    ]
    if len(grids) != 4:
        raise ValueError("Expected four charts")
    rows = defaultdict(lambda: defaultdict(list))
    delta = []
    for j, i in enumerate(grids):
        yaxis = paths[i + 2]["rect"]
        xaxis = paths[i + 4]["rect"]
        lo, hi = RANGES[page.number][j]
        for q in paths[i + 5 : (grids + [len(paths)])[j + 1]]:
            if not q["fill"]:
                continue
            series = COLORS.index(round(q["fill"][0], 3))
            for x, y in markers(q, series):
                if x > xaxis.x1:
                    continue  # legend
                day = 100 * (x - xaxis.x0) / xaxis.width
                val = hi - (hi - lo) * (y - yaxis.y0) / yaxis.height
                if not 0 <= day <= 100 or not lo <= val <= hi:
                    raise ValueError("Outside axes")
                delta.append(abs(day - round(day)))
                rows[j, series][round(day)].append(val)
    return rows, {
        "symbols": len(delta),
        "max_day_residual": max(delta),
        "distinct": sum(map(len, rows.values())),
    }


def salpea(root, strict=False, only_controls=False):
    import pymupdf

    with pymupdf.open(root / "pone.0073756.s004.pdf") as doc:
        panels, meta = zip(*(read_page(p) for p in doc), strict=True)
    if len(panels) != 3 or any(
        len(t) != 19 or t.keys() != panels[0].keys() for t in panels
    ):
        raise ValueError("Inconsistent panels")
    paths = []
    for key in sorted(panels[0]):
        if only_controls and key[1]:
            continue
        days = sorted(set.intersection(*(set(t[key]) for t in panels)))
        if strict:
            days = [d for d in days if all(len(t[key][d]) == 1 for t in panels)]
        path = np.array([[d, *[np.mean(t[key][d]) for t in panels]] for d in days])
        paths.append((key[0], path))
    return paths, list(meta)
