"""Read the two pinned publication tables into memory, never into a public export."""

import hashlib
import os
import struct
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "cll.docx": (
        BASE + "PMC8812042.1/12885_2022_9221_MOESM1_ESM.docx",
        "520ba536dc522a8ddf2036cdd9bbd64eb90a7c2ccbfbfc081c0f455e39b22d26",
    ),
    "2363336.pdf": (
        BASE + "PMC2363336.1/PMC2363336.1.pdf",
        "be4bf90b2ad6f63c4b3106d4c827518bde635a9db3646f0c6e6d4b24cfd9b886",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, download=False, files=FILES):
    root = Path(root)
    if download:
        root.mkdir(exist_ok=True, parents=True, mode=0o700)
    for name, (url, h) in files.items():
        p = root / name
        if not p.exists() and download:
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
                tmp = Path(out.name)
            try:
                with (
                    urllib.request.urlopen(url, timeout=90) as f,
                    tmp.open("wb") as dest,
                ):
                    while block := f.read(1048576):
                        dest.write(block)
                        if dest.tell() > 8000000:
                            raise ValueError("file too big")
                if digest(tmp) != h:
                    raise ValueError(f"source changed {name}")
                os.replace(tmp, p)
            finally:
                tmp.unlink(missing_ok=True)
        if digest(p) != h:
            raise ValueError(name)
    return root


def part(path, i):
    with ZipFile(path) as z:
        b = z.read(f"word/media/image{i}.emf")
    k = 0
    rows = defaultdict(list)
    while k < len(b):
        t, n = struct.unpack_from("<II", b, k)
        if not 8 <= n <= len(b) - k:
            raise ValueError("EMF length")
        if t == 84:
            x, y, m, o = struct.unpack_from("<iiII", b, k + 36)
            val = b[k + o : k + o + 2 * m].decode("utf-16-le").strip()
            if val:
                rows[y].append((x, val))
        k += n
    width = 18 + i
    out = [
        [s for _, s in sorted(v)]
        for y, v in sorted(rows.items())
        if y >= 130 and len(v) == width
    ]
    if len(out) != 26 or len({r[0] for r in out}) != 26:
        raise ValueError("row count")
    return out


def leukemia(path):
    a, b = part(path, 1), part(path, 2)
    data = []
    for pa, pb in zip(a, b, strict=True):
        if pa[0] != pb[0]:
            raise ValueError("different row order")
        initial, later, reported = map(float, pb[6:9])
        if abs(later / initial * 100 - reported) > 1.2:
            raise ValueError("change discrepancy")
        if pb[9] != (
            "shorter" if reported < 95 else "longer" if reported > 105 else "-"
        ):
            raise ValueError("status")

        def value(s):
            return np.nan if s == "N/A" else float(s)

        data.append(
            [
                initial,
                float(pa[1]),
                int(pa[2] == "M"),
                int(pa[10] == "yes"),
                float(pa[9]),
                float(pb[2]),
                np.log1p(value(pb[10])),
                np.log(value(pb[11])),
                int(float(pa[14]) > float(pa[9])),
                later,
            ]
        )
    return np.asarray(data)


def lymphoma(path):
    rows = defaultdict(list)
    with pymupdf.open(path) as doc:
        for x, y, _, _, s, *_ in doc[4].get_text("words"):
            if 110 < y < 518:
                rows[round(y, 1)].append((int(x), s))
    cases = []
    for _, row in sorted(rows.items()):

        def at(lo, hi, row=row):
            (value,) = [s for x, s in row if lo < x < hi]
            return float(value) if value != "ND" else np.nan

        if min(row)[0] < 80:
            cases.append([])
        cases[-1].append(
            [at(90, 126), at(170, 215), at(390, 433), at(435, 490), at(493, 544)]
        )
    if len(cases) != 16 or len(rows) != 45:
        raise ValueError("case count")
    selected = []
    for records in cases:
        first = records[0]
        if first[0] != 1:
            raise ValueError("baseline index")
        if first[1] or not np.all(np.isfinite(first)):
            continue
        follow = [v for v in records if v[1] > 0 and np.isfinite(v[2])]
        if not follow:
            continue
        earliest = min(v[1] for v in follow)
        y = np.mean([v[2] for v in follow if v[1] == earliest])
        selected.append([first[2], first[4], first[3], y])
    if len(selected) != 6:
        raise ValueError("complete cases")
    return np.asarray(selected)
