"""Read the public summary biomarkers, study visits and mortality file locally."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
DIGE = {
    "PLAN.md": "94744adc84c4857e3cf0ccc0a5b0429f0f64d14cf20fa95f61ec4e916fdbd5fa",
    "inputs.json": "510571b090c2aca14ec20f91930603348aebd2f4ee8a916b2d50379743ecd3c1",
}
SCORE = [
    "HorvathAge",
    "HannumAge",
    "PhenoAge",
    "GrimAgeMort",
    "HorvathTelo",
    "CD8TPP",
    "CD4TPP",
    "Nkcell",
    "Bcell",
    "MonoPP",
    "NeuPP",
    "WTDN4YR",
]


CBC = {
    "LAB25.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB25.xpt",
        "f69ef53e50fb3eea6a9e03b0e1167f201ecdb6ad485793002f4f7bee100fbd45",
    ),
    "L25_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L25_B.xpt",
        "4bce7e5622c4b79b9965d7869875e05dae547c4b222fd89db47b8efb430b85f3",
    ),
}


def verify(folder, download=False, extra=False):
    for filename, h in DIGE.items():
        if sha256((HERE / filename).read_bytes()).hexdigest() != h:
            raise ValueError(filename + " changed")
    folder = Path(folder).expanduser().resolve()
    if folder.is_relative_to(HERE.parents[2]):
        raise ValueError("Use a cache outside the checkout")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    inventory = json.loads((HERE / "inputs.json").read_text())
    if extra:
        inventory.update(CBC)
    for name, (url, h) in inventory.items():
        p = folder / name
        if not p.exists() and download:
            with urlopen(url, timeout=90) as stream:
                data = stream.read()
            if sha256(data).hexdigest() != h:
                raise ValueError(name + " source changed")
            with p.open("xb") as f:
                p.chmod(0o600)
                f.write(data)
        if sha256(p.read_bytes()).hexdigest() != h:
            raise ValueError(name + " differs")
    return folder


class Survey(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    strata: np.ndarray
    unit: np.ndarray


def table(path):
    import pyreadstat as ps

    read = ps.read_sas7bdat if path.suffix == ".sas7bdat" else ps.read_xport
    d, _ = read(path, encoding="LATIN1", output_format="dict")
    ids = d.pop("SEQN")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate key")
    return {
        i: dict(zip(d, row, strict=True))
        for i, row in zip(ids, zip(*d.values(), strict=True), strict=True)
    }


def us(folder, year, cells=False):
    old = year == 1999
    demo = table(folder / ("DEMO.xpt" if old else "DEMO_B.xpt"))
    clocks = table(folder / "dnmepi.sas7bdat")
    for t in (
        ["TELO_A", "LAB18", "LAB11", "SMQ"]
        if old
        else ["TELO_B", "L40_B", "L11_B", "SMQ_B"]
    ):
        for i, r in table(folder / (t + ".xpt")).items():
            demo[i].update(r)
    if cells:
        cbc = table(folder / ("LAB25.xpt" if old else "L25_B.xpt"))
    out = []
    for line in (
        (folder / f"NHANES_{year}_{year + 1}_MORT_2019_PUBLIC.dat")
        .read_text()
        .splitlines()
    ):
        if line[14] != "1" or line[15] not in "01" or not line[45:48].strip().isdigit():
            continue
        dead = line[15] == "1"
        months = int(line[45:48])
        if not dead and months < 120:
            continue
        k = int(line[:6])
        if k not in clocks:
            continue
        g = demo[k].get
        age = g("RIDAGEYR")
        if not 50 <= age < 85:
            continue
        ever = g("SMQ020")
        smoke = g("SMQ040") if ever == 1 else 0
        if not (ever == 2 or (ever == 1 and smoke in [1, 2, 3])):
            continue
        labs = np.array(
            [g("LBXSCR" if old else "LBDSCR"), g("LBXCRP"), g("LBXSGL"), g("TELOMEAN")],
            float,
        )
        if not np.all(labs > 0):
            continue
        if old:
            labs[0] = 1.013 * labs[0] + 0.147
        v = [
            age,
            g("RIAGENDR") == 1,
            smoke == 3,
            smoke in [1, 2],
            *np.log(labs),
            *(clocks[k][code] for code in SCORE),
        ]
        if not np.isfinite(np.asarray(v, float)).all() or v[-1] <= 0:
            continue
        if cells:
            measured = np.array(
                [
                    cbc.get(k, {}).get(z)
                    for z in ("LBXLYPCT", "LBXMOPCT", "LBXNEPCT", "LBXEOPCT")
                ],
                float,
            )
            if not np.isfinite(measured).all():
                continue
            v[-1:-1] = list(measured)
        out.append(
            [*v[:-1], int(dead and months <= 120), v[-1], g("SDMVSTRA"), g("SDMVPSU")]
        )
    a = np.array(out, float)
    if a.shape[1] != 23 + 4 * cells or not np.isfinite(a).all():
        raise ValueError("survey shape")
    return Survey(
        a[:, :-4], a[:, -4], a[:, -3], a[:, -2].astype(int), a[:, -1].astype(int)
    )


class Visit(NamedTuple):
    trend: np.ndarray
    blood: np.ndarray
    history: np.ndarray
    y: np.ndarray
    group: np.ndarray


def sweden(folder, baseline=False):
    import openpyxl

    w = openpyxl.load_workbook(
        folder / "elife-51507-supp2.xlsx", read_only=True, data_only=True
    )
    people = defaultdict(list)
    try:
        w.active.reset_dimensions()
        for r in w.active.iter_rows(min_row=2, max_col=15, values_only=True):
            people[r[1]].append([r[2], r[5], {"men": 1, "women": 0}[r[4]], *r[6:]])
    finally:
        w.close()
    if len(people) != 845 or sum(map(len, people.values())) != 3973:
        raise ValueError("coverage")

    def panel(telo):
        out = []
        for items in people.values():
            a = np.array(sorted(items, key=lambda r: r[1]), float)
            a[:, 3] = np.log(a[:, 3])
            use = slice(3, 4) if telo else slice(8, None)
            x = a[
                (a[:, 1] >= 50)
                & (a[:, 1] < 85)
                & np.isfinite(a[:, : 8 if telo else None]).all(1)
            ]
            if not len(x):
                continue
            q = x[0]
            if baseline:
                out.append(([q[1], q[2], 0.0], q[3:8], q[use], q[use], q[0]))
                continue
            rows = a[(np.round(a[:, 1] - q[1], 3) >= 5) & np.isfinite(a[:, use]).all(1)]
            if not len(rows):
                continue
            out.append(
                (
                    [q[1], q[2], round(rows[0, 1] - q[1], 3)],
                    q[3:8],
                    q[use],
                    rows[0, use],
                    q[0],
                )
            )
        return Visit(*(np.array(v) for v in zip(*out, strict=True)))

    return panel(True) if baseline else (panel(False), panel(True))
