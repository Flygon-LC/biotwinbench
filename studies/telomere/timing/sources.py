"""Read the public UW tracks, hg19 annotations and control TP colour key."""

import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).parent
UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
PAPERS = {
    "trio.zip": PMC + "PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip",
    "age.xlsx": PMC + "PMC13195165.1/41467_2026_71172_MOESM3_ESM.xlsx",
    "a.pdf": PMC + "PMC2858680.1/PMC2858680.1.pdf",
    "t.pdf": PMC + "PMC5009427.1/srep32510-s1.pdf",
}
CHROMS = [n for n in range(1, 23) if n not in {13, 14, 15, 21, 22}]
ARMS = [str(n) + a for n in CHROMS for a in "pq"]
# Earlier study, Fig 1E and 4B. Manual order, equal signs denote displayed ties.
FIRST = "17q 19q 3q 7p 12p 1p 9p 16p=11p 18q 19p 20q=5p 1q 10p 17p 16q 2q 8q 9q 6p 18p 12q 8p 20p 4p=5q 10q 3p 6q 7q 11q 2p=4q"
SECOND = "17q 19q 20q=16q 9p=5p 18q 17p 16p 20p 1p 8q 1q 2q=10p 12p=11p=19p 7p 18p 4p 3q 12q 6p 5q 9q 8p 10q 7q=4q 6q 11q 2p 3p"


def order(text):
    pairs = [(k, i) for i, group in enumerate(text.split()) for k in group.split("=")]
    if len(pairs) != 34 or set(dict(pairs)) != set(ARMS):
        raise ValueError("Check the transcription")
    return np.array([dict(pairs)[k] for k in ARMS])


def control(path):
    import pymupdf

    with pymupdf.open(path) as doc:
        shapes = doc[1].get_drawings()
    colors = {
        round(s["fill"][0], 3): s["rect"].x0
        for s in shapes
        if s["fill"] and 349 < s["rect"].y0 < 353 and s["rect"].width < 12
    }
    if len(colors) != 6:
        raise ValueError("Unexpected legend")
    ends = [
        s
        for s in shapes
        if s["fill"] and 27 < s["rect"].width < 32 and s["rect"].y0 < 300
    ]
    if len(ends) != 44:
        raise ValueError("Unexpected endpoints")
    result = {}
    for n, (start, stop) in enumerate([(70, 135), (140, 200), (205, 245), (260, 300)]):
        row = sorted(
            [s for s in ends if start < s["rect"].y0 < stop], key=lambda s: s["rect"].x0
        )
        for j in range(len(row) // 2):
            chrom = (1, 6, 13, 21)[n] + j
            pair = sorted(row[2 * j : 2 * j + 2], key=lambda s: s["rect"].y0)
            if abs(pair[0]["rect"].x0 - pair[1]["rect"].x0) > 3:
                raise ValueError("Misaligned colour boxes")
            for arm, s in zip("pq", pair, strict=True):
                result[str(chrom) + arm] = colors[round(s["fill"][0], 3)]
    if not result["19q"] == min(colors.values()) or not result["15p"] == max(
        colors.values()
    ):
        raise ValueError("Legend direction")
    return np.array([result[k] for k in ARMS])


def fetch(folder, download):
    files = json.loads((HERE / "sources.json").read_text())
    folder.mkdir(exist_ok=True, parents=True)

    def get(item):
        k, digest = item
        p = folder / k
        if p.resolve().parent != folder.resolve():
            raise ValueError("Cache escape")
        if download and not p.exists():
            url = PAPERS.get(
                k,
                UCSC
                + (
                    "encodeDCC/wgEncodeUwRepliSeq/"
                    if k.endswith(".bigWig")
                    else "database/"
                )
                + k,
            )
            with urlopen(url, timeout=120) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Source changed")
            p.write_bytes(data)
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Bad input")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, files.items()))
    return [folder / k for k in files if k.endswith(".bigWig")]


def geometry(folder):
    def table(name):
        with gzip.open(folder / (name + ".txt.gz"), "rt") as h:
            for r in h:
                yield r.rstrip().split("\t")

    bands = list(table("cytoBand"))
    limits = {}
    for n in CHROMS:
        name = "chr" + str(n)
        rows = [r for r in bands if r[0] == name]
        length = max(int(r[2]) for r in rows)
        middle = max(int(r[2]) for r in rows if r[3].startswith("p"))
        limits[name] = length, middle, rows[0][-1], rows[-1][-1]
    gaps = list(table("gap"))
    measures = {}
    for k in ("cpgIslandExt", "refGene"):
        lookup = {c: set() for c in limits}
        for r in table(k):
            c, x = (
                (r[1], int(r[2]))
                if k == "cpgIslandExt"
                else (r[2], int(r[4] if r[3] == "+" else r[5]) - int(r[3] == "-"))
            )
            if c in lookup:
                lookup[c].add(x)
        measures[k] = lookup
    cov = []
    for arm in ARMS:
        name = "chr" + arm[:-1]
        n, cent, p, q = limits[name]
        long = arm.endswith("q")
        left = n - 500000 if long else 0
        right = left + 500000
        stain = q if long else p
        gap = sum(
            max(0, min(right, int(r[3])) - max(left, int(r[2])))
            for r in gaps
            if r[1] == name
        )
        cov.append(
            [
                int(long),
                np.log(n),
                np.log(n - cent if long else cent),
                int(stain.removeprefix("gpos")) if stain.startswith("gpos") else 0,
                gap / 500000,
                *[sum(left <= x < right for x in m[name]) for m in measures.values()],
            ]
        )
    return np.array(cov)


def signals(path):
    import pyBigWig

    out = []
    with pyBigWig.open(str(path)) as bw:
        for arm in ARMS:
            c = "chr" + arm[:-1]
            n = bw.chroms(c)
            row = []
            for a, b in (
                (0, 500000),
                (500000, 1000000),
                (1000000, 2000000),
                (2000000, 4000000),
            ):
                left, right = (a, b) if arm.endswith("p") else (n - b, n - a)
                row.extend(
                    bw.stats(c, left, right, type=k, exact=True)[0]
                    for k in ("mean", "coverage")
                )
            out.append(row)
    return np.array(out, dtype=float)


def data(folder, download=False):
    paths = fetch(folder, download)
    tracks = {}
    for p in paths:
        name = re.fullmatch("wgEncodeUwRepliSeq(.*)WaveSignalRep[12].bigWig", p.name)[1]
        tracks.setdefault(name, []).append(signals(p))
    tracks = {k: np.mean(v, axis=0) for k, v in tracks.items()}
    return (
        geometry(folder),
        tracks,
        np.array([order(FIRST), order(SECOND), control(folder / "t.pdf")]),
    )


def blood(folder):
    from io import BytesIO
    from zipfile import ZipFile

    import openpyxl

    with ZipFile(folder / "trio.zip") as z:
        book = openpyxl.load_workbook(
            BytesIO(z.read("sfig1_source_data.xlsx")), read_only=True, data_only=True
        )
        rows = list(book["sfig1hij"].values)
        book.close()
    if rows[0][:3] != ("chr_arm", "telomere_length", "role"):
        raise ValueError("Length metadata")
    age = openpyxl.load_workbook(folder / "age.xlsx", data_only=True)
    table = list(age["Supplementary Data 7"].values)
    slopes = {r[0]: r for r in table if str(r[0]).startswith("chr")}
    out = []
    for arm in ARMS:
        key = "chr" + arm
        v = [r[1] for r in rows[1:] if r[0] == key and r[2] == "child"]
        out.append([np.median(v), len(v), slopes[key][1], -slopes[key][6]])
    return np.array(out, float)
