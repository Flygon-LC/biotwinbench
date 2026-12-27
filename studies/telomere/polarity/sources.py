"""Match public summary statistics to the frozen TeloBench SNP panels."""

import gzip
import hashlib
import http.client
import json
import math
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from studies.telomere.fibrosis import direction, holdout
from studies.telomere.fibrosis.sources import ROOT as OLD
from studies.telomere.fibrosis.sources import (
    align,
    alt,
    candidates,
    checked,
)

ROOT = Path(__file__).resolve().parent
PLAN = "51000aa547215068c2edafe628c202d41f94886c32dedb37d42f17e502eda8a4"
FILES = {
    "adeno": ("004744", "571", "07435b81b04e877c2531342e9e8859f3"),
    "squamous": ("004750", "708", "97fbcf26cf54502514af31193929ad24"),
}
PANELS = ("initial", "fresh", "screen")
ANCHORS = {"rs2293607", "rs7705526", "rs1265164", "rs182059586", "rs35640778"}


def obtain(folder, label, download):
    code, efo, md5 = FILES[label]
    name = f"28604730-GCST{code}-EFO_0000{efo}.h.tsv.gz"
    file = folder / name
    url = f"https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST004001-GCST005000/GCST{code}/harmonised/{name}"
    return verified(
        file, download, url, md5, {"004744": 476074097, "004750": 476619578}[code]
    )


def verified(file, download, url, md5, size):
    if not file.exists() and download:
        file.parent.mkdir(exist_ok=True, parents=True)
        temp = file.with_suffix(".partial")
        while (pos := temp.stat().st_size if temp.exists() else 0) < size:
            end = min(size, pos + (8 << 20)) - 1
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={pos}-{end}"}
            )
            for retry in range(6):
                try:
                    with urllib.request.urlopen(request, timeout=60) as fh:
                        if (
                            fh.headers.get("Content-Range")
                            != f"bytes {pos}-{end}/{size}"
                        ):
                            raise ValueError("Unexpected range")
                        chunk = fh.read()
                        if len(chunk) != end - pos + 1:
                            raise OSError("Partial data")
                    break
                except (OSError, http.client.HTTPException):
                    if retry == 5:
                        raise
                    time.sleep(retry + 1)
            with temp.open("ab") as target:
                target.write(chunk)
        with temp.open("rb") as fh:
            if hashlib.file_digest(fh, "md5").hexdigest() != md5:
                raise ValueError(f"Check or remove partial download {temp}")
        temp.replace(file)
    with file.open("rb") as fh:
        if hashlib.file_digest(fh, "md5").hexdigest() != md5:
            raise ValueError(f"Source mismatch {file}")
    return file


def panels():
    return [candidates()[1], holdout.panel(), direction.panel()]


def extract(file):
    wanted = {
        (str(r[1]).encode(), str(r[2]).encode()) for panel in panels() for r in panel
    }
    selected = defaultdict(list)
    with gzip.open(file) as fh:
        fields = fh.readline().decode().split()
        if (
            fields[2:8]
            != [
                "hm_chrom",
                "hm_pos",
                "hm_other_allele",
                "hm_effect_allele",
                "hm_beta",
                "hm_odds_ratio",
            ]
            or fields[10] != "hm_effect_allele_frequency"
            or fields[20] != "standard_error"
        ):
            raise ValueError("Header changed")
        for line in fh:
            _, _, chrom, pos, _ = line.split(b"\t", 4)
            if (chrom, pos) not in wanted:
                continue
            row = line.decode().strip("\r\n").split("\t")
            selected[int(chrom), int(pos)].append(
                [chrom, pos, row[5], row[4], row[6], row[20], row[10]]
            )
    results = {}
    for panel in panels():
        for r in panel:
            key = r[3]
            if key in results:
                raise ValueError("Repeated id")
            results[key] = align(r, selected[r[1], r[2]])
    return results


def merge(pairs):
    checked(ROOT / "PLAN.md", PLAN)
    blood, base = candidates()
    anchors = [(r[1], r[2]) for r in base if r[3] in ANCHORS]
    if len(anchors) != 5:
        raise ValueError("Missing anchors")
    output = {}
    for name, panel, lung in zip(
        PANELS,
        panels(),
        ["susceptibility", "fresh_clinical", "screen_clinical"],
        strict=True,
    ):
        ipf = json.loads((OLD / (lung + ".json")).read_text())["aligned"]
        excluded = Counter()
        data = []
        for r in panel:
            key = r[3]
            if key not in ipf:
                excluded["no_ipf"] += 1
                continue
            val = alt(r, blood["us"]["EUR"]) if name == "initial" else r[10]
            if val is None:
                excluded["no_us"] += 1
                continue
            a, s = [pairs[k][key] for k in FILES]
            if isinstance(a, str) or isinstance(s, str):
                excluded["adeno_" + a if isinstance(a, str) else "squamous_" + s] += 1
                continue
            sign = 1 if r[8] <= 0.5 else -1
            region = any(r[1] == c and abs(r[2] - pos) <= 1000000 for c, pos in anchors)
            pal = set(r[4:6]) in (set("AT"), set("CG"))
            effects = [z for beta, se, _ in (a, s, ipf[key]) for z in (sign * beta, se)]
            if not all(math.isfinite(v) for v in [val, *effects]):
                raise ValueError("Nonfinite")
            data.append(
                [
                    key,
                    r[1],
                    r[2],
                    r[5] if sign == 1 else r[4],
                    min(r[8], 1 - r[8]),
                    int(region),
                    int(pal),
                    sign * val,
                    *effects,
                ]
            )
        output[name] = {"excluded": dict(excluded), "data": data}
    return output
