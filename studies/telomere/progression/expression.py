"""Read selected columns from the public TCGA PanCanAtlas matrix locally."""

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from urllib.request import Request

import numpy as np

from .sources import GDC, get

RNA = GDC + "data/3586c0da-64d0-4b74-a449-5ff4d9136611"
HASH = "674b19b7ed9ae4c5ef35ee2824936429aa5d46c0735a3d180f41552fcbbdb658"
SIZE = 1882540959
PANEL = ["PCNA", "MCM2", "AURKA", "TOP2A", "CCNB1"]
EXCLUDE = set(
    PANEL
    + [
        "MKI67",
        "POT1",
        "C18orf54",
        "C21orf81",
        "CCT6P1",
        "CEP72",
        "EHMT2",
        "HELLS",
        "LIN9",
        "LOC81691",
        "MCM4",
        "PAXIP1",
        "POLE2",
        "TERT",
        "TERC",
    ]
)


def download_file(target):
    # The repository supports byte ranges. Check the complete file before use.
    tmp = target.with_suffix(".partial")
    step = 40000000
    with tmp.open("wb") as f:
        f.truncate(SIZE)

    def chunk(lo):
        hi = min(SIZE, lo + step) - 1
        for retry in range(3):
            try:
                data = get(Request(RNA, headers={"Range": f"bytes={lo}-{hi}"}))
                if len(data) != hi - lo + 1:
                    raise ValueError("Invalid range length")
                with tmp.open("r+b") as f:
                    f.seek(lo)
                    f.write(data)
                return
            except OSError:
                if retry == 2:
                    raise
                time.sleep(2)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(chunk, range(0, SIZE, step)))
    with tmp.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != HASH:
            raise ValueError("Matrix checksum failed")
    tmp.replace(target)


def read(folder, keys, download):
    p = folder / "rna.full"
    if download and not p.exists():
        download_file(p)
    with p.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != HASH:
            raise ValueError("RNA release changed")
        f.seek(0)
        header = next(csv.reader([next(f).decode()], delimiter="\t"))[1:]
        idx = {x: i for i, x in enumerate(header)}
        if len(header) != len(idx) or len(set(keys)) != len(keys):
            raise ValueError("RNA registration")
        take = np.array([idx[k] for k in keys])
        table = {}
        duplicate = set()
        for line in f:
            h, arr = line.split(b"\t", 1)
            symbol = h.decode().strip('"').split("|")[0]
            if not symbol or symbol == "?":
                continue
            if symbol in table:
                duplicate.add(symbol)
                continue
            values = arr.split(b"\t")
            if len(values) != len(idx):
                raise ValueError("RNA width")
            try:
                data = np.array(
                    [
                        values[j] if values[j] not in (b"NA", b"") else np.nan
                        for j in take
                    ],
                    float,
                )
            except ValueError:
                continue
            table[symbol] = np.log1p(np.maximum(data, 0))
    for name in duplicate:
        del table[name]
    names = sorted(table)
    return names, np.array([table[k] for k in names]).T
