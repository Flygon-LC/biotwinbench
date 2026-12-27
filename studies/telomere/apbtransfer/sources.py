"""Read microscopy calls and continuous DNA measurements from pinned workbooks."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

from studies.telomere.heldpanel import sources as panel

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13718010.1/12885_2026_16151_MOESM1_ESM.xlsx"
PIN = "6c86a95a1fc26f2d240fc40e6e50316b47bf355e1fcd647345e053eb9c13bab5"


def perot(cache, download=False):
    path = panel.check_cache(cache, download) / "perot1.xlsx"
    if path.is_symlink():
        raise ValueError("Cache symlink")
    fetch = download and not path.exists()
    with urlopen(URL, timeout=90) if fetch else path.open("rb") as stream:
        data = stream.read(2_000_000)
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Unexpected Perot workbook")
    if fetch:
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(data)
            tmp = Path(f.name)
        tmp.replace(path)
    book = load_workbook(BytesIO(data), read_only=True, data_only=True)
    try:
        header, *rows = book["Table S1"].iter_rows(
            min_row=11, max_col=4, values_only=True
        )
    finally:
        book.close()
    if header != ("Tumor name", "APB", "C-circle \n(CC)", "TL"):
        raise ValueError("Unexpected tumor table")
    if (
        len(rows) != 98
        or len({r[0] for r in rows}) != 98
        or any(not r[0] for r in rows)
    ):
        raise ValueError("Missing or duplicate tumors")
    calls = np.array([r[1] for r in rows])
    if set(calls) != {"APB+", "APB-", "ND"}:
        raise ValueError("Unknown tumor imaging label")
    observed = calls != "ND"
    x = np.array([r[2:4] for r in rows], dtype=float)
    if observed.sum() != 62 or not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError("Unexpected tumor coverage")
    return x, observed, (calls[observed] == "APB+").astype(float)


def wu(cache, download=False):
    cache = panel.check_cache(cache, download)
    logged, _, _, flags, _ = panel.load(cache, download)
    book = panel.workbook(cache, 3, download)
    try:
        head, *rows = book["Table S2"].values
    finally:
        book.close()
    if (head[8], head[14], head[15], head[22]) != (
        "C-Circle_%DOS16",
        "APB_Index_",
        "APB__Quadrant",
        "Telomere_Content",
    ):
        raise ValueError("Unexpected cell-line table")
    x = np.array([(r[8], r[22]) for r in rows], dtype=float)
    calls = np.array([r[15] for r in rows])
    if set(calls) != {"ND", "Positive", "Negative", "Dim", "Infrequent"}:
        raise ValueError("Unknown cell-line imaging label")
    if (
        not np.isfinite(x).all()
        or x.min() < 0
        or not np.allclose(np.log2(1 + x[:, 1]), logged[:, 0])
    ):
        raise ValueError("Invalid or misaligned cell-line data")
    measured = calls != "ND"
    index = np.array(
        [r[14] for r, ok in zip(rows, measured, strict=True) if ok], dtype=float
    )
    keep = measured & ~flags.any(axis=1)
    if not np.isfinite(index).all() or measured.sum() != 60 or keep.sum() != 50:
        raise ValueError("Unexpected cell-line coverage")
    return x[keep], calls[keep]
