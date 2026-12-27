"""HG002 reference-line assay transfer. Shared public sources with the matched study."""

import gzip
import io
import re
import struct
import zlib
from collections import defaultdict
from hashlib import sha256
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from .sources import BASE, HEAD, molecule

SCHMIDT = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM10_ESM.zip"
SANCHEZ = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11189511.1/41467_2024_49007_MOESM10_ESM.zip"
FILE = "pedigree/HG002.hg38_telos.to_hg002.F2308.center.txt.gz"


def get_inputs(folder, download):
    def get(name, url, digest, partial=False):
        p = folder / name
        if download and not p.exists():
            p.parent.mkdir(exist_ok=True, parents=True)
            if partial:
                start, n = 139196210, 3246801
                url = Request(
                    url, headers={"Range": f"bytes={start}-{start + n + 239}"}
                )
            with urlopen(url, timeout=120) as src:
                buf = src.read()
            if partial:
                if (
                    sha256(buf).hexdigest()
                    != "8a4120bd4c7f6ac287e84ccd5c1816f0172335801f4d692b3dd623b206c5ca21"
                ):
                    raise ValueError("Block mismatch")
                i = 30 + sum(struct.unpack_from("<HH", buf, 26))
                buf = zlib.decompress(buf[i : i + n], -15)
            if sha256(buf).hexdigest() != digest:
                raise ValueError("Reference mismatch")
            p.write_bytes(buf)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Reference mismatch")
        return p

    pb = get(
        FILE,
        BASE + FILE,
        "919598190d7478dad13c1b938fc08ac17c5880bb461ecf1321c9e24ece62633e",
    )
    one = get(
        "Fig. 3.xlsx",
        SCHMIDT,
        "34a3e4df2af9f4fa64a3ff43e95d754bd49fb06cc2b027b8c11f7c33e9e644c2",
        True,
    )
    two = get(
        "sanchez.zip",
        SANCHEZ,
        "9526cdddcbbf793ba0e17fbc9007c82d2f50073e31b0e946e1de4e97c3e26c9b",
    )
    return pb, one, two


def read(paths):
    pb, one, two = paths
    groups = [defaultdict(list) for _ in range(3)]
    with gzip.open(pb, "rb") as fp:
        if next(fp).split()[:12] != HEAD:
            raise ValueError("Reference header")
        mapping = defaultdict(list)
        for row in fp:
            t = row.split(b"\t")
            match = re.fullmatch(r"chr([0-9]+)_(PATERNAL|MATERNAL)", t[0].decode())
            if not match or int(t[9]) > -2000 or int(t[10]) < 1000:
                continue
            key = match[1] + {"-": "p", "+": "q"}[t[2].decode()] + match[2][0]
            mapping[molecule(t[6])].append((key, int(t[10])))
        for values in mapping.values():
            if len(values) == 1:
                groups[0][values[0][0]].append(values[0][1])
    wb = load_workbook(one, read_only=True, data_only=True)
    for row in wb["Fig. 3"].iter_rows(min_row=2, values_only=True):
        hap, chrom, _, arm = row[4:]
        if chrom and arm:
            groups[1][chrom[3:] + arm.lower() + hap[0]].append(row[2])
    wb.close()
    with ZipFile(two) as z:
        wb = load_workbook(
            io.BytesIO(z.read("Source Data File.xlsx")), read_only=True, data_only=True
        )
        for key, val in wb["HG002_AlleleSpecific"].iter_rows(
            min_row=3, values_only=True
        ):
            if key:
                groups[2][key[3:]].append(val)
        wb.close()
    return groups


def score(groups, beta, minimum):
    rows = []
    for i in range(1, 23):
        for side in "pq":
            if side == "p" and i in (13, 14, 15, 21, 22):
                continue
            a = [[g[str(i) + side + k] for k in "PM"] for g in groups]
            if min(len(x) for pair in a for x in pair) < minimum:
                continue
            contrasts = [
                np.log1p(np.quantile(u, 0.75)) - np.log1p(np.quantile(v, 0.75))
                for u, v in a
            ]
            rows.append([i, np.log(len(a[0][0]) / len(a[0][1])), *contrasts])
    chrom, depth, x, *y = np.asarray(rows).T

    def refit(z, t):
        return np.array(
            [
                z[j]
                * np.linalg.lstsq(z[chrom != k, None], t[chrom != k], rcond=None)[0][0]
                for j, k in enumerate(chrom)
            ]
        )

    out = {"ends": len(rows), "chromosomes": len(set(chrom))}
    for study, t in zip(["schmidt", "sanchez"], y, strict=True):
        models = {
            "zero": 0,
            "identity": x,
            "transferred": beta * x,
            "local": refit(x, t),
            "depth": refit(depth, t),
        }
        out[study] = {
            "sign_matches": int((x * t > 0).sum()),
            "rmse": {k: np.mean((v - t) ** 2) ** 0.5 for k, v in models.items()},
        }
    return out
