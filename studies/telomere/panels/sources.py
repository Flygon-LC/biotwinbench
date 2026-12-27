"""Public processed GEO data. No sample-level results written. Keep the cache private."""

import csv
import gzip
import hashlib
import os
import re
import tempfile
import urllib.request
from collections import defaultdict
from itertools import compress
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/"
PLAT = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL{}&targ=self&form=text&view=full"


def series(acc):
    return f"{GEO}{acc[:-3]}nnn/{acc}/matrix/{acc}_series_matrix.txt.gz"


FILES = {
    "GSE49710.gz": (
        series("GSE49710"),
        "2a9270dce21e64e94023c81f4b48c08f81480c1cf3b81666b5c92ad0ae9866ef",
    ),
    "GSE62564.gz": (
        series("GSE62564"),
        "da4e05c3390a59d4fd86707f2f08fd6712f9f526837af28288d6d0294ba45e21",
    ),
    "GSE85047.gz": (
        series("GSE85047"),
        "cc92ba6c78dc7d3251dd71bb8639a99dd43acd6c374ffc855612cc05118fdffc",
    ),
    "seq.gz": (
        GEO + "GSE62nnn/GSE62564/suppl/GSE62564_SEQC_NB_RNA-Seq_log2RPM.txt.gz",
        "4a4b51cbda6f81ac50225f67dd690b16711eb3c7063f827626a18896c744b882",
    ),
    "agilent": (
        PLAT.format("16876"),
        "7e49e85165aa1b3b0805f6935c8040b7b2009b95095095226f3bff1485bd92cd",
    ),
    "affy": (
        PLAT.format("5175"),
        "3be5239103db6045baf2dce67a1221d695b6008a179bea2ba4506bc13844da22",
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
                    urllib.request.urlopen(url, timeout=180) as f,
                    tmp.open("wb") as dest,
                ):
                    while block := f.read(1048576):
                        dest.write(block)
                        if dest.tell() > 130000000:
                            raise ValueError("file too big")
                if digest(tmp) != h:
                    raise ValueError(f"source changed {name}")
                os.replace(tmp, p)
            finally:
                tmp.unlink(missing_ok=True)
        if digest(p) != h:
            raise ValueError(name)
    return root


def meta(p):
    with gzip.open(p, "rt") as f:
        rows = []
        for r in csv.reader(f, delimiter="\t"):
            if not r:
                continue
            if r[0] == "!Sample_title":
                rows = [{"title": v} for v in r[1:]]
            if r[0] == "!Sample_geo_accession":
                keys = r[1:]
            if r[0] == "!Sample_characteristics_ch1":
                for row, v in zip(rows, r[1:], strict=True):
                    if v:
                        k, value = v.split(": ", 1)
                        if k in row:
                            raise ValueError("duplicate attribute")
                        row[k] = value
            if r[0] == "ID_REF":
                if r[1:] != keys or len(set(keys)) != len(rows):
                    raise ValueError("sample alignment")
                return rows
    raise ValueError("missing samples")


def clinical(folder):
    a, b, n = [meta(folder / (x + ".gz")) for x in ["GSE49710", "GSE62564", "GSE85047"]]
    if (len(a), len(b), len(n)) != (498, 498, 283):
        raise ValueError("cohort")
    first = []
    for i, (r, s) in enumerate(zip(a, b, strict=True), 1):
        same = (
            r["title"] == f"SEQC NB patient {i:03}"
            and s["title"] == f"SEQC_NB{i:03} [2]"
            and r["Sex"] == s["Sex"]
            and r["age at diagnosis"] == s["age"]
            and r["death from disease"] == s["os bin"]
            and r["progression"] == s["efs bin"]
            and r["dataset"]
            == {"Training": "1", "Validation": "2"}[s["training/validation"]]
        )
        if not same:
            raise ValueError(f"SEQC mismatch at position {i}")
        first.append(
            [
                s["age"],
                r["inss stage"].replace("4S", "5"),
                r["mycn status"],
                s["os day"],
                s["os bin"],
                r["dataset"],
            ]
        )
    second = []
    for v in n:

        def yn(k, v=v):
            return {"yes": 1, "no": 0, "NA": np.nan}[v[k]]

        second.append(
            [
                v["age_at_diagnosis(days)"],
                v["inss"].removeprefix("st").replace("4s", "5"),
                yn("mycn_amplification"),
                v["overall_survival_time(days)"],
                yn("event_overall"),
                0,
            ]
        )

    def numeric(rows):
        x = np.array(
            [[float(t) if t not in ("NA", "N/A") else np.nan for t in r] for r in rows]
        )
        if np.nanmin(x) < 0:
            raise ValueError("invalid days")
        return x

    return numeric(first), numeric(second)


def mappings(folder):
    ag, aff, ref = {}, {}, defaultdict(set)
    for name, lookup in [("agilent", ag), ("affy", aff)]:
        with (folder / name).open(encoding="latin1") as f:
            for line in f:
                v = line.rstrip("\r\n").split("\t")
                if not v[0].isdigit():
                    continue
                if name == "agilent":
                    k = v[17]
                    k = {"NOLA1": "GAR1", "NOLA2": "NHP2", "NOLA3": "NOP10"}.get(k, k)
                    ids = v[14].split("|")
                else:
                    parts = v[9].split(" /// ")[0].split(" // ")
                    if len(parts) < 2:
                        continue
                    k = parts[1]
                    ids = [
                        t[0]
                        for group in v[9].split(" /// ")
                        if len(t := group.split(" // ")) > 1 and t[1] == k
                    ]
                if not re.fullmatch("[A-Z0-9][A-Z0-9.-]*", k):
                    continue
                lookup[v[0]] = k
                for s in ids:
                    if s.startswith("NM_"):
                        ref[s.split(".")[0]].add(k)
    return (
        ag,
        aff,
        {r: next(iter(names)) for r, names in ref.items() if len(names) == 1},
    )


def expr(path, lookup, n, select=None):
    values = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            key, _sep, s = line.rstrip("\r\n").partition("\t")
            if key == "RefSeqID" and s.split("\t") != [
                f"SEQC_NB{i:03}" for i in range(1, n + 1)
            ]:
                raise ValueError("RNA order")
            key = key.strip('"')
            if key not in lookup:
                continue
            parts = s.split("\t")
            if len(parts) != n:
                raise ValueError("unaligned assay")
            if select is not None:
                if len(select) != n:
                    raise ValueError("unaligned selection")
                parts = list(compress(parts, select))
            if "" in parts or "null" in parts:
                continue
            a = np.array(parts, dtype=float)
            if np.isfinite(a).all() and np.ptp(a) > 0:
                values[lookup[key]].append(a)
    keys = sorted(values)
    rows = np.vstack([r for k in keys for r in values[k]])
    for start in range(0, len(rows), 256):
        chunk = rows[start : start + 256]
        z = rankdata(chunk, axis=1)
        chunk[:] = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    starts = np.cumsum([0] + [len(values[k]) for k in keys[:-1]])
    sums = np.add.reduceat(rows, starts, axis=0)
    scale = sums.std(axis=1)
    scaled = sums / np.where(scale > 1e-8, scale, 1)[:, None]
    return {k: v for k, v, sd in zip(keys, scaled, scale, strict=True) if sd > 1e-8}


def load(folder, download=False):
    folder = verify(folder, download)
    first, second = clinical(folder)
    ag, aff, ref = mappings(folder)
    a = expr(folder / "GSE49710.gz", ag, 498)
    b = expr(folder / "GSE85047.gz", aff, 283)
    r = expr(folder / "seq.gz", ref, 498)
    return first, second, r, a, b
