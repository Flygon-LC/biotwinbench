"""Public workbook and digitized adult gradients. No individual rows in outputs."""

from hashlib import sha256
from urllib.request import urlopen

import numpy as np
import xlrd

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC3355073.1/pgen.1002696.s005.xls"
DIGEST = "271fa74a4b4e17ce9f97ed7c028544e5505bd47102980891e5392555de2128fc"
# Figure 1b of doi:10.1038/s42003-022-03521-7. Distances in PDF points, y increases down.
# Bulk lymphocytes, naive T, memory T, B, granulocytes, CD57+.
ENDS = np.array(
    [
        [122.39, 202.81],
        [91.56, 176.14],
        [150.49, 212.96],
        [101.387, 162.027],
        [109.767, 169.051],
        [163.41, 240.41],
    ]
)
RATES = (ENDS[:, 0] - ENDS[:, 1]) / 35.945 / (81.4 - 18)
LABELS = "LNMBGK"


def load(folder, download=False):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "aub.xls"
    if download and not path.exists():
        with urlopen(URL, timeout=90) as r:
            content = r.read()
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError("wrong workbook")
        path.write_bytes(content)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("workbook changed")
    book = xlrd.open_workbook(file_contents=raw)
    result = {}
    for i, (name, count) in enumerate([("fresh", 391), ("frozen", 445)], 1):
        sheet = book.sheet_by_name(f"Data Set {i}")
        if sheet.nrows != count + 1 or sheet.row_values(0) != [
            "age",
            "gender",
            "Lympho",
            "Granulo",
            "CD45RA pos /CD20 neg",
            "CD45RA neg /CD20 neg",
            "CD45RA pos /CD20 pos",
            "CD45RA pos /CD57 pos",
        ]:
            raise ValueError("wrong sheet")
        rows = [sheet.row_values(k) for k in range(1, count + 1)]
        sex = np.array([{"M": 0, "F": 1}[r[1].strip().upper()] for r in rows])
        x = np.array(
            [
                [np.nan if r[k] == "" else float(r[k]) for k in (0, 2, 4, 5, 6, 3, 7)]
                for r in rows
            ]
        )
        if np.nanmin(x[:, 1:]) <= 0:
            raise ValueError("nonpositive length")
        result[name] = (x, sex)
    return result


def panel(data, n=4):
    x, sex = data
    x = x[:, : 1 + n]
    ok = (x[:, 0] >= 18) & (x[:, 0] <= 81.4) & np.isfinite(x).all(1)
    return x[ok], sex[ok]


def colonies(folder, download):
    import csv
    from collections import defaultdict

    path = folder / "colonies.tsv"
    url = "https://raw.githubusercontent.com/machadoheather/lymphocyte_somatic_mutation/97ca0dcb0b75ab36324d95438e608a0c3ae60dde/02_mutation_burden_analysis/colonyinfo_telo_AX001_KX001_KX002_KX003_TX001_TX002_CB001.txt"
    digest = "4361d14bd48ae2e7c09eff081190355d3929e709a17283c05f0f0b07e8dcbb8a"
    if download and not path.exists():
        with urlopen(url, timeout=90) as r:
            payload = r.read()
        if sha256(payload).hexdigest() != digest:
            raise ValueError("wrong colony source")
        path.write_bytes(payload)
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError("colony source changed")
    by = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(content.decode().splitlines(), delimiter="\t"):
        v = float(row["Telomere"]) / 1000
        if np.isfinite(v) and v > 0:
            by[row["Donor"], row["Tissue"], float(row["Age"])][
                row["Cell.type2"]
            ].append(v)
    return by
