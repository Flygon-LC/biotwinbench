"""Assemble measurement pairs in memory. Publish no specimen or donor codes."""

import time
from collections import Counter
from contextlib import closing
from hashlib import sha256
from urllib.request import Request, urlopen

import numpy as np
from openpyxl import load_workbook

from studies.telomere.terra.sources import load as original

# Same two sources and byte-range handling as the existing external lung replay.
FILES = {
    "table1.xlsx": (
        "https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/729/S-EPMC5571729/Files/NIHMS893058-supplement-Supplementary_Table_1.xlsx",
        "8f0bee540b3ab746d23106698faf88fe7c2e6f651b7c9698eb132c10cdb3010f",
    ),
    "ddr.xlsx": (
        "https://api.gdc.cancer.gov/data/5dd5a767-8f9f-4579-abee-b1306a4d0ad2",
        "aaa533307fc3e684640da0d54ea2688bbfeea545e17b4d5a9067cf4fc5cf6ef5",
    ),
}


def download_checked(url, digest):
    # BioStudies mirrors can drop long responses. Only resume a matching byte range.
    data = bytearray()
    ceiling = 60000000
    for trial in range(6):
        offset = len(data)
        try:
            req = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urlopen(req, timeout=75) as resp:
                if resp.status == 206:
                    if not resp.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("wrong range")
                elif resp.status == 200:
                    data.clear()
                else:
                    raise OSError("unexpected response")
                while chunk := resp.read(131072):
                    data.extend(chunk)
                    if len(data) > ceiling:
                        raise ValueError("download too large")
            if sha256(data).hexdigest() == digest:
                return data
            if not resp.headers.get("Accept-Ranges") or len(data) <= offset:
                data.clear()
        except OSError:
            if trial == 5:
                raise
        time.sleep(1)
    raise ValueError("changed or incomplete source table")


def fetch(folder, download):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        file = folder / name
        if download and not file.exists():
            data = download_checked(url, digest)
            with file.open("xb") as f:
                file.chmod(0o600)
                f.write(data)
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("file changed: " + name)


def pcawg(folder, download):
    d = original(folder, download, junctions=True)
    ix = ~np.char.endswith(d["g"], "-US")
    return {
        "g": d["g"][ix],
        "site": d["g"][ix],
        "cov": d["core"][ix, :8],
        "tumor": d["dna"][ix, 0],
        "blood": d["dna"][ix, 1],
    }


def measures(rows):
    by_assay = {}
    for r in rows:
        for j in (6, 11):
            k = r[j]
            info = (*r[:4], *r[j + 2 : j + 5])
            if k in by_assay and by_assay[k] != info:
                raise ValueError("ambiguous assay")
            by_assay[k] = info
    return by_assay


def match(r, d):
    out = []
    for j in (6, 11):
        a, b = (d[r[j + k]] for k in [2, 3])
        if (
            a[0] != r[0]
            or b[0] != r[0]
            or a[1] != r[2]
            or b[1] != r[2]
            or a[2] != r[1]
            or (a[3], b[3]) != tuple(r[3].split("-"))
            or a[4:6] != b[4:6]
            or a[4:6] != r[j : j + 2]
            or min(a[6], b[6]) <= 0
            or not np.isclose(a[6] / b[6], r[j + 4])
        ):
            raise ValueError("inconsistent pair")
        out.extend([a[6], b[6]])
    return out


def tcga(folder, download, *, third=False, reserve=False):
    fetch(folder, download)
    with closing(
        load_workbook(folder / "table1.xlsx", read_only=True, data_only=True)
    ) as w:
        clinical = {
            r[2]: r for r in w["Unpaired Set"].iter_rows(min_row=2, values_only=True)
        }
        d = measures(w["Replicate Samples"].iter_rows(min_row=2, values_only=True))
        pairs = [r for r in w["Replicate Pairs"].iter_rows(min_row=2, values_only=True)]
    with closing(
        load_workbook(folder / "ddr.xlsx", read_only=True, data_only=True)
    ) as w:
        ref = {r[1]: r for r in w.worksheets[7].iter_rows(min_row=5, values_only=True)}
    others = [
        r
        for r in pairs
        if r[3] in ("TP-NT", "TM-NB") and r[5] in ("WGS vs WXS", "LPS vs WXS")
    ]
    pairs = [r for r in pairs if r[3] == "TP-NB"]
    dual = [r for r in pairs if r[5] == "WGS vs LPS"]
    pairs = [r for r in pairs if r[5] in ["WGS vs WXS", "LPS vs WXS"]]
    if (len(clinical), len(ref), len(pairs)) != (18430, 9125, 1312):
        raise ValueError("inventory changed")
    selected = {}
    for r in sorted(pairs, key=lambda r: (r[7] != "WGS", r[8], r[9], r[13], r[14])):
        values = match(r, d)
        selected.setdefault(r[2], (r, values))
    if reserve:
        if third:
            raise ValueError("choose one analysis")
        exclude = set(selected)
        selected = {}
        for r in sorted(
            others,
            key=lambda r: (r[3] != "TP-NT", r[7] != "WGS", r[8], r[9], r[13], r[14]),
        ):
            if r[2] not in exclude:
                selected.setdefault(r[2], (r, match(r, d)))
        if exclude.intersection(selected):
            raise ValueError("donor reused")
    if third:
        triples = {
            (r[8], r[9]): (r, match(r, d)) for r in pairs if r[5] == "WGS vs WXS"
        }
        selected = {r[2]: (r, match(r, d)) for r in dual}
        if len(selected) != len(dual) or len(dual) != 114:
            raise ValueError("unexpected genome pairs")
    out = {}
    counts = {"comparisons": len(pairs), "people": len(selected)}
    types = (
        [("genomes", "WGS"), ("three", "WGS")]
        if third
        else [("G", "WGS"), ("L", "LPS")]
    )
    for panel, code in types:
        rows = []
        for r, values in selected.values():
            if r[7] != code or r[1] not in ref or r[1] not in clinical:
                continue
            t = clinical[r[1]]
            q = ref[r[1]]
            if (
                t[1] != r[2]
                or q[0] != r[2]
                or t[10] not in ("male", "female")
                or t[3] != r[3][:2]
            ):
                raise ValueError("mismatched metadata")
            age = float(t[9]) if t[9] is not None else np.nan
            core = [
                age,
                np.isnan(age),
                t[10] == "female",
                q[34],
                q[35],
                float(q[36] > 0) if q[36] is not None else np.nan,
                q[5],
                q[27],
            ]
            extra = {}
            group = "/".join([r[0], r[6], r[11]])
            if reserve:
                group = "/".join([r[3], code, group])
            if panel == "three":
                key = r[8], r[9]
                if key not in triples:
                    continue
                other, reads = triples[key]
                if reads[:2] != values[:2] or other[2] != r[2]:
                    raise ValueError("unaligned")
                group += "/" + other[11]
                extra = {"exome": reads[3], "exome_tumor": reads[2]}
            rows.append(
                {
                    "site": r[0],
                    "g": group,
                    **extra,
                    "joint": r[6] == r[11],
                    "cov": np.asarray(core, dtype=float),
                    "tumor": values[0],
                    "blood": values[1],
                    "xtumor": values[2],
                    "xblood": values[3],
                }
            )
        sizes = Counter(x["g"] for x in rows)
        counts[panel + "Matched"] = len(rows)
        rows = [x for x in rows if sizes[x["g"]] >= (5 if panel == "three" else 10)]
        if not rows:
            continue
        out[panel] = {k: np.asarray([x[k] for x in rows]) for k in rows[0]}
    return out, counts
