"""Pinned public measurements. No identifiers or individual reads in exports."""

import struct
import zlib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from openpyxl import load_workbook

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM"
SUMMARY = "41467_2024_48917_MOESM5_ESM.xlsx"
TIMES = np.array([66.2, 68.7, 71.4, 85.0, 96.0, 106.1])
LABELS = [
    f"{n}{s}"
    for n in range(1, 23)
    for s in "pq"
    if s == "q" or n not in (13, 14, 15, 21, 22)
]
CHROM = np.array([int(x[:-1]) for x in LABELS])
FIG = (
    "Fig. 2.xlsx",
    153710070,
    31544435,
    "e555d864c9dfab9fe3a11bd07f24f5782c822793d49133affedc78641152fe8b",
    "47fba81fa417a365ca6e9e324f893a8cafb1eaaf3c59a915de9bb753ffcd014c",
)


def verify(data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected study input")


def figure(folder, download, block=FIG):
    name, offset, n, part, digest = block
    f = folder / name
    if not f.exists() and download:
        size = n + 240
        req = Request(
            BASE + "10_ESM.zip",
            headers={"Range": f"bytes={offset}-{offset + size - 1}"},
        )
        with urlopen(req, timeout=180) as r:
            if r.status != 206:
                raise ValueError("Byte ranges required")
            buf = r.read(size + 1)
        verify(buf, part)
        i = 30 + sum(struct.unpack_from("<HH", buf, 26))
        data = zlib.decompress(buf[i : i + n], -15)
        verify(data, digest)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        f.write_bytes(data)
    verify(f.read_bytes(), digest)
    return f


def read(folder: Path, download=False):
    wb = load_workbook(figure(folder, download), read_only=True, data_only=True)
    groups = defaultdict(list)
    try:
        rows = wb["Fig. 2f"].iter_rows(values_only=True)
        if next(rows)[2:] != ("cell_line", "chromosomes", "arm", "telomere_len"):
            raise ValueError("Figure schema")
        for _, _, stage, chrom, arm, value in rows:
            groups[stage, chrom, arm].append(float(value))
    finally:
        wb.close()
    f = folder / SUMMARY
    digest = "0238108e1fe067ddceadd314471cc419d818fe424f513799e72055d46287bd96"
    if download and not f.exists():
        with urlopen(BASE + "5_ESM.xlsx", timeout=90) as r:
            data = r.read(200000)
        verify(data, digest)
        f.write_bytes(data)
    verify(f.read_bytes(), digest)
    book = load_workbook(f, read_only=True, data_only=True)
    try:
        summary = list(book.active.values)[1:]
    finally:
        book.close()
    if len(groups) != len(summary) or len(summary) != 264:
        raise ValueError("Missing ends")
    out = {}
    for stage, _, chrom, arm, n, mean, sd, _, _, median, *rest in summary:
        x = np.sort(groups[stage, chrom, arm])
        if (
            len(x) != n
            or x.min() <= 0
            or abs(x.mean() - mean) > 1e-6
            or np.median(x) != median
        ):
            raise ValueError("Summary mismatch")
        out[float(stage.split("_")[1]), chrom[3:] + arm.lower()] = x
    return [[out[t, k] for k in LABELS] for t in TIMES]


OTHER = [
    (
        "Fig. 1.xlsx",
        193737696,
        26132179,
        "4bf1a4bbcf7649626e9587c70ae1b8e86dede5ce14a2e5697528903903866155",
        "b48b6cb6ff6ff11354f1a9d814647199eb517f17e4f6c4414556818fa3cd46b7",
    ),
    (
        "Supplementary  Fig. 5.xlsx",
        121168282,
        18027494,
        "b2d8ee3bc838d17a592802c1a001e2b14cff18845b3656ade2b7dc25505577db",
        "1a36e9e000b7ec624b5d5c81af389c59ad24b787dbd07582a50df40203e55af6",
    ),
    (
        "Supplementary  Fig. 6.xlsx",
        219870279,
        1633513,
        "74895ab5ab76088d51f0ab4fbacd5336e9d7f6cbeff41dc58c26f3355182ca59",
        "e7b86636e14ada4b9dad903f5139c00167e7a9a787ec91d7c7d0eb7c8c31ca7c",
    ),
]


def others(folder, download):
    data = []
    for j, (spec, tab) in enumerate(
        zip(
            OTHER,
            ["Fig. 1e", "Supplementary Fig. 5c", "Supplementary Fig. 6d"],
            strict=True,
        )
    ):
        wb = load_workbook(
            figure(folder, download, spec), read_only=True, data_only=True
        )
        groups = defaultdict(lambda: defaultdict(list))
        try:
            rows = wb[tab].iter_rows(values_only=True)
            header = next(rows)
            if header[-3] != "chromosomes" or header[-1] != "telomere_len":
                raise ValueError("Unexpected data columns")
            for r in rows:
                chrom, arm, value = r[-3:]
                if chrom is None and j == 0:
                    continue
                name = str(r[3]) if not j else (str(r[2]), int(r[4]))
                groups[name][chrom[3:] + arm.lower()].append(float(value))
        finally:
            wb.close()
        data.append(
            {
                k: [np.sort(v.get(label, [])) for label in LABELS]
                for k, v in groups.items()
            }
        )
    hg, fib, ips = data
    if len(hg) != 2 or len(fib) != 8 or len(ips) != 6 or not ips.keys() <= fib.keys():
        raise ValueError("Pair mismatch")
    return [tuple(hg[k] for k in sorted(hg))], [(fib[k], ips[k]) for k in sorted(ips)]
