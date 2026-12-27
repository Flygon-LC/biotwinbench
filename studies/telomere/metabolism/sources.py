"""Extract matched baseline and follow-up panels from two checksum-pinned supplements."""

from pathlib import Path

import numpy as np

from studies.telomere.longitudinal.adults import FILES as SOURCE
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).parent
BOOK = "EDM2-9-e70210-s001.xls"
FILES = {
    "creles.dta": SOURCE["creles.dta"],
    BOOK: (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC13580824.1/" + BOOK,
        "d31635a25503373d20da0aab8ee86bd0b68529ba23921fa31177db0cc453199e",
    ),
}


def panel(x, y):
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (x[:, :6] <= 0).any()
        or (y <= 0).any()
    ):
        raise ValueError("Invalid study panel")
    a, b = x.copy(), y.copy()
    for v in (a, b):
        v[:, :4] = np.log(v[:, :4])
    return a, b


def costa(path):
    import pandas as pd

    cols = ["ts_num", "hbsaju", "tgsaju", "tothdlratio", "sistolica", "diastolica"]
    extra = ["age", "male", "idsujeto", "wave", "yrinterv", "mointerv", "nicoya"]
    tab = pd.read_stata(path, columns=cols + extra, convert_categoricals=False)
    a, b = [
        tab.loc[tab.wave == i]
        .set_index("idsujeto", verify_integrity=True)
        .sort_index()
        .astype(float)
        for i in (1, 2)
    ]
    b = b.reindex(a.index)
    months = 12 * (b.yrinterv - a.yrinterv) + b.mointerv - a.mointerv
    ok = (
        months.between(18, 30)
        & a.notna().all(axis=1)
        & (a[cols] > 0).all(axis=1)
        & (b[cols] > 0).all(axis=1)
    )
    groups = []
    for region in (0, 1):
        j = ok & (a.nicoya == region)
        groups.append(
            panel(
                a.loc[j, cols + ["age", "male"]].to_numpy(), b.loc[j, cols].to_numpy()
            )
        )
    if [len(x) for x, y in groups] != [664, 151]:
        raise ValueError("Regional panel changed")
    return groups


def ukraine(path):
    import xlrd

    book = xlrd.open_workbook(path, on_demand=True)
    try:
        sh = book.sheet_by_index(0)
        fields = [41, 12, 10, 14, 8, 24, 26]
        header = [str(k).strip() for k in sh.row_values(0)]
        if [header[k] for k in fields] != [
            "LTL",
            "HbA1c",
            "TG",
            "ТС",
            "HDL-C",
            "Systolic BP",
            "Diastolic BP",
        ] or [header[k + 1] for k in fields] != [
            "LTL F",
            "HbA1c F",
            "TG F",
            "TC F",
            "HDL-C F",
            "Systolic BP F",
            "Diastolic BP F",
        ]:
            raise ValueError("Wrong study columns")
        if len(set(sh.col_values(0)[1:])) != sh.nrows - 1:
            raise ValueError("Duplicate subject")
        x, y = [], []
        for j in range(1, sh.nrows):
            if not all(
                sh.cell_type(j, k + t) == xlrd.XL_CELL_NUMBER
                and sh.cell_value(j, k + t) > 0
                for k in fields
                for t in [0, 1]
            ):
                continue

            def visit(t, j=j):
                tl, hb, tg, tc, hdl, sys, dia = [
                    sh.cell_value(j, k + t) for k in fields
                ]
                return [tl, hb, tg, tc / hdl, sys, dia]

            x.append(
                visit(0) + [sh.cell_value(j, 2), {"m": 1, "f": 0}[sh.cell_value(j, 1)]]
            )
            y.append(visit(1))
    finally:
        book.release_resources()
    if len(x) != 29:
        raise ValueError("Unexpected eligible count")
    return panel(np.array(x), np.array(y))


def samples(folder, download=False):
    p = verify(folder, download, FILES)
    train, test = costa(p / "creles.dta")
    return train, {"Nicoya": test, "Ukraine": ukraine(p / BOOK)}
