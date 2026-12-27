"""Read the minimum public fields used for scoring. Discard local sample keys."""

import csv
from xml.etree import ElementTree as ET

import numpy as np

from biotwinbench.simulators.telomere_tracking import curve
from studies.telomere.infancy.sources import FILES as AGES
from studies.telomere.infancy.sources import LATE
from studies.telomere.tissues.sources import verify

NL = "pone.0246400.s001.xlsx"
IA = "Iowa-007801.csv"
FILES = {
    LATE: AGES[LATE],
    NL: (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC7853438.1/" + NL,
        "74cb8214255e30c86585dffbf42919293c99ac7f82e3f0f56df5bb341ce89792",
    ),
    IA: (
        "https://iro.uiowa.edu/view/fileRedirect?instCode=01IOWA_INST&filePid=13974737000002771&download=true",
        "2f56d845c36d76e11ad228cceef94d358ccfa9f729c15c8572f997f93ba1963f",
    ),
}


def curves(path):
    table = next(ET.parse(path).iter("table-wrap"))
    rows = [
        ["".join(c.itertext()).strip() for c in r.iter("td")] for r in table.iter("tr")
    ]
    if (
        rows[4][1:4] != ["birth", "11.2", "10.3"]
        or rows[5][1:4] != ["1", "10.0", "9.9"]
        or rows[2][1:4] != ["1–18", "−126", "−74"]
    ):
        raise ValueError("Curve table changed")
    return curve(11.2, 10.0, -126), curve(10.3, 9.9, -74)


def dutch(path):
    import openpyxl

    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        it = iter(w["Study data"].values)
        if next(it) != ("Study number", "Sex", "LTL 3 months", "LTL 2 years"):
            raise ValueError("Changed columns")
        rows = list(it)
        if list(w["Legends"].values)[1] != ("Sex", "0=male, 1=female"):
            raise ValueError("Sex coding")
    finally:
        w.close()
    if len(rows) != 145 or len({row[0] for row in rows}) != 145:
        raise ValueError("Inventory")
    a = np.array([row[1:] for row in rows], float)
    if np.any(a[:, 1:] <= 0) or not np.isin(a[:, 0], [0, 1]).all():
        raise ValueError("Invalid ratio or coding")
    x, y = np.log(a[:, 1:]).T
    if (np.isfinite(x).sum(), np.isfinite(y).sum(), np.isfinite(x + y).sum()) != (
        125,
        132,
        112,
    ):
        raise ValueError("Unexpected visits")
    return x, y, 1 - a[:, 0]


def samples(path, tissues):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        data = []
        seen = set()
        for row in rows:
            if not any(row.values()):
                continue
            sid = row["Sample ID"]
            if not sid or sid in seen:
                raise ValueError("Invalid or duplicated record")
            seen.add(sid)
            data.append(
                [
                    float(row["Age"]),
                    {"M": 1, "F": 0}[row["Sex"]],
                    *[float(row[s + " T/S Ratio"] or "nan") for s in tissues],
                ]
            )
    a = np.asarray(data)
    if (
        a.shape != (47, 2 + len(tissues))
        or np.any(a[:, 2:] <= 0)
        or not np.isfinite(a[:, :2]).all()
    ):
        raise ValueError("Invalid source")
    a[:, 2:] = np.log(a[:, 2:])
    return a


def oral(path):
    a = samples(
        path, ["Pre Blood", "Pre Buccal", "Pre Saliva", "Post Buccal", "Post Saliva"]
    )
    panels = {}
    for k, j in [("buccal", 3), ("saliva", 4)]:
        rows = a[np.isfinite(a[:, [j, j + 2]]).all(1)]
        if len(rows) != 9:
            raise ValueError("Unexpected oral pairs")
        panels[k] = rows[:, [0, 1, j]], rows[:, 2:3], rows[:, j + 2]
    return panels


def iowa(path):
    a = samples(path, ["Pre Blood", "Pre Buccal", "Pre Saliva", "Cortex", "Post Blood"])
    panels = {}
    for label, mask in [
        ("cortex", np.isfinite(a[:, 2:5]).any(1) & np.isfinite(a[:, 5])),
        ("two", np.isfinite(a[:, [2, 4, 5]]).all(1)),
        ("blood", np.isfinite(a[:, [2, 6]]).all(1)),
    ]:
        b = a[mask]
        panels[label] = (
            (b[:, :3], b[:, 3:5], b[:, 6])
            if label == "blood"
            else (b[:, :2], b[:, [2, 4]] if label == "two" else b[:, 2:5], b[:, 5])
        )
    if [len(y) for z, x, y in panels.values()] != [30, 18, 24]:
        raise ValueError("Eligibility changed")
    return panels


def load(folder, download=False):
    p = verify(folder, download, FILES)
    return curves(p / LATE), dutch(p / NL), iowa(p / IA)
