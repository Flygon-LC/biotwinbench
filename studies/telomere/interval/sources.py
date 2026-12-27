"""Aggregate public GEO series. Keep sample-level arrays in memory only."""

import csv
import gzip
import hashlib
import os
import re
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/"
PLATFORMS = {
    "105777": "10558",
    "153470": "13376",
    "87411": "6480",
    "59515": "10558",
    "55374": "10558",
    "20181": "96",
}


def source(name):
    acc = name.split(".")[0]
    group = acc[:-3] + "nnn" if len(acc) > 6 else "GPLnnn"
    if acc.startswith("GSE"):
        return BASE + f"series/{group}/{acc}/matrix/{acc}_series_matrix.txt.gz"
    if acc == "GPL13376":
        return "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL13376&targ=self&form=text&view=full"
    return BASE + f"platforms/{group}/{acc}/annot/{acc}.annot.gz"


FILES = {
    "GPL10558.gz": (
        source("GPL10558.gz"),
        "c914fdbe1130906ce3b9c97f5a75280591c89c617c168fb687c641f683e76b45",
    ),
    "GPL13376": (
        source("GPL13376"),
        "bd7e61ff688d53482e191b14fbff9f948432a2a9da3a16d276b125c664328f12",
    ),
    "GPL6480.gz": (
        source("GPL6480.gz"),
        "aacec81b2d95f183f0827b43e769388a92917811b81920c13ecc8fe148c5a3ab",
    ),
    "GPL96.gz": (
        source("GPL96.gz"),
        "88e0b22362bac779eb220b3b185c80faa6510a92b9358eaad159a561ab4351c4",
    ),
    "GSE105777.gz": (
        source("GSE105777.gz"),
        "5b8c839abe5891c323141947ae1bf3a589b99c334b0546279dc2dd391c967f39",
    ),
    "GSE153470.gz": (
        source("GSE153470.gz"),
        "9d89ec2055e410aa12a339b092904af0df06734937e1fc7e7eb2698a38764492",
    ),
    "GSE20181.gz": (
        source("GSE20181.gz"),
        "42e0ec13c3f46351fce9b3ff0a7cb9024c29bfb1f8235b713b94af9453c21471",
    ),
    "GSE55374.gz": (
        source("GSE55374.gz"),
        "0fed7fbc9b472b1323e4bfa34b7d168cdbc9249dea945b5206c981e2629494f7",
    ),
    "GSE59515.gz": (
        source("GSE59515.gz"),
        "87d5f35aabe487835b2a0b7f30c78f47e87bef27d64c5c507307f0c8fbce0bc5",
    ),
    "GSE87411.gz": (
        source("GSE87411.gz"),
        "0e1dbb3d82cd57f8d41583460fcf7867d65206355dcae002859301eb3e21c975",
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
                    urllib.request.urlopen(url, timeout=1200) as f,
                    tmp.open("wb") as dest,
                ):
                    while block := f.read(1048576):
                        dest.write(block)
                        if dest.tell() > 250000000:
                            raise ValueError("file too big")
                if digest(tmp) != h:
                    raise ValueError(f"source changed {name}")
                os.replace(tmp, p)
            finally:
                tmp.unlink(missing_ok=True)
        if digest(p) != h:
            raise ValueError(name)
    return root


def annotations(folder, platform):
    native = platform == "13376"
    lookup = {}
    coords = defaultdict(set)
    with (
        open(folder / "GPL13376", encoding="latin1")
        if native
        else gzip.open(folder / f"GPL{platform}.gz", "rt", encoding="latin1")
    ) as f:
        for line in f:
            v = line.split("\t")
            if len(v) < 15:
                continue
            sym = v[12 if native else 2]
            if not re.fullmatch("[A-Z][A-Z0-9.-]*", sym):
                continue
            lookup[v[0]] = sym
            if platform == "10558":
                arm = re.match(r"^([0-9XY]+[pq])", v[13])
                pos = re.match(r"Chromosome [0-9XY]+, NC_[0-9.]+ \((\d+)\.\.", v[14])
                if arm and pos:
                    coords[sym].add((arm[1], int(pos[1])))
    return lookup, {s: next(iter(v)) for s, v in coords.items() if len(v) == 1}


def key(n, r):
    if n == "32072":
        return (
            "32072",
            r["prepost-pair"],
            {
                "pre-neoadjuvant systemic therapy": 0,
                "post-neoadjuvant systemic therapy": 1,
            }.get(r["treatment"], -1),
        )
    if n == "31161":
        _, group, visit, code = r["title"].split(", ")
        return group, code, {"baseline": 0, "relapse": 1}[visit]
    title = r["title"]
    if n == "105777":
        m = re.fullmatch(r"AI\.Treated\.(\d+)([BS])", title)
        if m:
            return "train", m[1], {"baseline (B)": 0, "surgery (S)": 1}[r["timepoint"]]
        m = re.fullmatch(r"(\d+)([DS]) \[reanalysis\]", title)
        return "untreated", m[1], {"diagnosis": 0, "surgery": 1}[r["sampling time"]]
    if n == "153470":
        m = re.fullmatch(r"breast tumour (\d+)([AB])", title)
        return n, m[1], {"baseline(A)": 0, "surgery(B)": 1}[r["timepoint"]]
    if n == "87411":
        m = re.search(r"Patient ID_(\d+)_(BL|[wW]2|M)", r["source_name_ch2"])
        if m[1] != r["studynum"]:
            raise ValueError("study key mismatch")
        return n, m[1], int(m[2] != "BL")
    if n == "59515":
        return (
            n,
            r["patient id"],
            {
                "pre-treatment": 0,
                "2 wks of letrozole treatment": 1,
                "3 months of letrozole treatment": 2,
            }[r["time point"]],
        )
    if n == "55374":
        m = re.fullmatch(
            r"Breast\.Tumour\.(ILC|IDC)\.(PreLet|2wLet|3mLet)\.patient(\d+)", title
        )
        return n, m[1] + m[3], ["PreLet", "2wLet", "3mLet"].index(m[2])
    if n == "20181":
        m = re.match(r"(\d+)([ABC])", title)
        return n, m[1], "ABC".index(m[2])
    raise ValueError(n)


def pairs(keys):
    groups = defaultdict(lambda: defaultdict(dict))
    for j, (group, k, t) in enumerate(keys):
        if t < 0:
            continue
        row = groups[group][k]
        if t in row:
            raise ValueError("duplicate visit")
        row[t] = j
    for group, rows in groups.items():
        for t in [1, 2]:
            both = [(v[0], v[t]) for _, v in sorted(rows.items()) if 0 in v and t in v]
            if both:
                yield group + ("_late" if t == 2 else ""), np.array(both).T


def matrix(path, n, lookup):
    rows = []
    symbols = []
    data = []
    with gzip.open(path, "rt") as f:
        for v in csv.reader(f, delimiter="\t"):
            if not v:
                continue
            if v[0] == "ID_REF":
                if [r["geo_accession"] for r in rows] != v[1:]:
                    raise ValueError("columns")
                break
            if v[0] == "!Sample_title":
                rows = [{"title": s} for s in v[1:]]
            if v[0] in (
                "!Sample_geo_accession",
                "!Sample_source_name_ch2",
                "!Sample_characteristics_ch1",
                "!Sample_characteristics_ch2",
            ):
                for r, s in zip(rows, v[1:], strict=True):
                    if "characteristics" in v[0]:
                        a, _, b = s.partition(": ")
                        r[a] = b
                    else:
                        r[v[0][8:]] = s
        keys = [key(n, r) for r in rows]
        for line in f:
            probe, _, tail = line.rstrip("\r\n").partition("\t")
            gene = lookup.get(probe.strip('"'))
            if gene is None:
                continue
            data.append(
                np.array(
                    [
                        x if x not in ("", "null", "NA") else "nan"
                        for x in tail.split("\t")
                    ],
                    float,
                )
            )
            symbols.append(gene)
    return keys, np.array(symbols), np.array(data)


def ranks(x):
    """Within-visit relative abundance. All ties receive their mean rank."""
    r = rankdata(x, axis=1, nan_policy="omit")
    count = np.isfinite(r).sum(1, keepdims=True)
    r -= (count + 1) * 0.5
    sd = np.sqrt(np.nansum(r * r, axis=1, keepdims=True) / np.maximum(1, count))
    return r / np.where(sd > 0, sd, np.nan)


def merge(symbols, x):
    names, index = np.unique(symbols, return_inverse=True)
    a = np.zeros((len(names), x.shape[1]))
    count = np.zeros_like(a)
    np.add.at(a, index, np.nan_to_num(x))
    np.add.at(count, index, np.isfinite(x))
    return dict(zip(names, ranks(a / np.where(count > 0, count, np.nan)), strict=True))


def aggregate(symbols, data, idx, targets):
    a, b = idx
    x = ranks(data[:, a])
    keep = np.isfinite(x).mean(1) >= 0.8
    base = merge(symbols[keep], x[keep])
    base = {s: v for s, v in base.items() if np.isfinite(v).mean() >= 0.8}
    y = keep & np.isin(symbols, targets)
    end = merge(symbols[y], ranks(data[y][:, b]))
    return base, end


def read(folder, targets):
    maps = {p: annotations(folder, p) for p in sorted(set(PLATFORMS.values()))}
    cohorts = {}
    for n, p in PLATFORMS.items():
        keys, symbols, data = matrix(folder / f"GSE{n}.gz", n, maps[p][0])
        for name, idx in pairs(keys):
            cohorts[name] = aggregate(symbols, data, idx, targets)
    return cohorts, maps["10558"][1]
