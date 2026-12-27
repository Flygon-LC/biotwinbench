"""Read three pinned public supplements locally, returning only analytic columns."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

DATA = {
    "cn": (
        "9195426-12884_2022_4801_MOESM1_ESM.xlsx",
        "667b641805f1eef02fba3480e2d6c11a4af03c8ae47a60242f2f05bdd0c24b9b",
        471,
    ),
    "de": (
        "10277745-Table1.xlsx",
        "2954cfffa302351f4a6a210d6625ee23f9da96e64b290ee096c2f0e68c00c96d",
        430,
    ),
    "it": (
        "8786209-pone.0261591.s002.xlsx",
        "eb2f312fa41eb2b671ac099b054996bf9ac782d7a1859e23a1482fbe12725dcd",
        181,
    ),
}


def read(folder: Path, key, download=False, *, plasma=False):
    name, digest, n = DATA[key]
    path = folder / name
    if not path.exists() and download:
        pmc, base = name.split("-", 1)
        with urlopen(
            f"https://pmc-oa-opendata.s3.amazonaws.com/PMC{pmc}.1/{base}", timeout=60
        ) as f:
            data = f.read(4_000_000)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Study input mismatch")
    if not path.exists():
        folder.mkdir(exist_ok=True, parents=True, mode=0o700)
        path.write_bytes(data)
    book = load_workbook(BytesIO(data), data_only=True, read_only=True)
    try:
        rows = [
            r for r in list(book.active.values)[1:] if isinstance(r[0], (float, int))
        ]
    finally:
        book.close()
    if len(rows) != n or len({r[0] for r in rows}) != n:
        raise ValueError("Unexpected participant count")

    def vals(*indices):
        return np.array(
            [
                [r[i] if type(r[i]) in (float, int) else np.nan for i in indices]
                for r in rows
            ]
        )

    if key == "cn":
        age, t, m = vals(1, 16, 18).T
        ok = (t > 0) & (m > 0) & np.isfinite(age)
        return {"age": age[ok], "t": t[ok], "m": m[ok]}
    if key == "de":
        ids = range(7, 11) if plasma else range(3, 7)
        age, tt, a, mm, b, y = vals(2, *ids, 11).T
        sex = np.array([{"Male": 1, "Female": 0}[r[1]] for r in rows])
        ok = np.isfinite(age + tt + a + mm + b)
        out = {
            "age": age,
            "t": a - tt,
            "m": b - mm,
            "cycles": vals(*ids),
            "base": np.c_[age, sex],
            "y": y,
        }
        return {k: v[ok] for k, v in out.items()}
    age, t, m, y, clock = vals(1, 33, 34, 38, 36).T
    if (
        not np.isfinite(age + t + m + y + clock).all()
        or not np.isin(y, [0, 1]).all()
        or y.sum() != 58
    ):
        raise ValueError("Outcome mismatch")
    return {
        "age": age,
        "t": t,
        "m": m,
        "base": np.c_[vals(1, 2, 3, 4, 5, 9, 13, 15), np.isnan(vals(13))],
        "clock": clock,
        "y": y,
    }


def paired(folder, key):
    """Keep both specimens aligned within a single read of the table."""
    name, digest, _ = DATA[key]
    data = (folder / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Unverified input")
    wb = load_workbook(BytesIO(data), read_only=True, data_only=True)
    try:
        cols = {"cn": [1, 16, 18, 17, 19], "de": [2, *range(3, 11)]}[key]
        values = np.array(
            [
                [r[i] for i in cols]
                for r in list(wb.active.values)[1:]
                if type(r[0]) in (float, int)
                and all(type(r[i]) in (float, int) for i in cols)
            ],
            float,
        )
    finally:
        wb.close()
    if key == "de":
        return values[:, 0], values[:, 2::2] - values[:, 1::2]
    values = values[(values[:, 1:] > 0).all(1)]
    return values[:, 0], values[:, 1:]


def families(folder, download=False):
    from zipfile import ZipFile

    path = folder / "trio-source.zip"
    if not path.exists() and download:
        with urlopen(
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip",
            timeout=90,
        ) as f:
            buf = f.read(24_000_000)
    else:
        buf = path.read_bytes()
    if (
        sha256(buf).hexdigest()
        != "4c0fff39330c04708053a0f3717c18b5f08dbede48e7042443930d9c393ef75d"
    ):
        raise ValueError("Trio archive mismatch")
    if not path.exists():
        path.write_bytes(buf)
    with ZipFile(BytesIO(buf)) as f:
        wb = load_workbook(
            BytesIO(f.read("fig2_source_data.xlsx")), read_only=True, data_only=True
        )
        try:
            rows = list(wb["fig2abc"].values)[1:]
        finally:
            wb.close()
    if len({r[0] for r in rows}) != 75:
        raise ValueError("Invalid family keys")
    us = np.array(
        [
            [a, ma - a, fa - a, y, m, p, note == "excluded for regression"]
            for _, _, a, y, ma, m, fa, p, note in rows
            if all(type(t) == int for t in [a, ma, fa])
        ]
    )
    if us.shape != (71, 7) or us[:, -1].sum() != 3:
        raise ValueError("Invalid age or flag counts")
    age, x = paired(folder, "cn")
    return {
        "cn": (age[:, None], x[:, [2, 0, 1]]),
        "us": (us[:, :3], us[:, 3:6]),
        "subset": (us[us[:, -1] == 0, :3], us[us[:, -1] == 0, 3:6]),
    }
