"""Independent, paired terminal assembly comparison, retaining only aggregate scores."""

import csv
import gzip
import io
import re
from collections import Counter, defaultdict
from hashlib import sha256
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import openpyxl

from .sources import DIGEST, HERE

NOTE = "0d6280bb1ddd618169637983dcca933d6958cbdc56cc07dd6970d129736e30fd"
UW = "https://s3.kopah.uw.edu/dubocd/HPRC_R2_Telomere_Dubocanin_2026/"
GH = "https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/bdc282f9b0c3bcfd41c85b7f09e98a3dd02804ea/data_tables/"
ASM = "assemblies_release2_v1.0.index.csv"
META = "hprc_release2_sample_metadata.csv"
SOURCES = {
    "all_diploid_alias.txt": (
        UW,
        "cc9c6c1b5a988a6aa070b56c09f1e4079c1a0cb6fe246d5a9a1818e71e7b20a9",
    ),
    "all_telos.bed.gz": (
        UW,
        "ed0f40ae9b7ab3efaf4601bb8e376b01bea5346d8cc19deb7a17603e0096b860",
    ),
    ASM: (GH, "9311710555ca61ab0227a09c2bf3194dc666f60c76ab691b1d6c1553b5f93ef1"),
    META: (
        GH + "sample/",
        "16503c78a616e34e1b1e529baa0d44460c4735020569725c30ebdc5897f68112",
    ),
}


def read(folder, download):
    for name, (url, digest) in SOURCES.items():
        path = folder / name
        if not path.exists() and download:
            with urlopen(url + name, timeout=120) as r:
                data = r.read(4000000)
            if sha256(data).hexdigest() != digest:
                raise ValueError("Changed HPRC download")
            with path.open("xb") as f:
                f.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed HPRC input")
    raw = (folder / "trio-source.zip").read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Changed trio input")
    with ZipFile(io.BytesIO(raw)) as z:
        wb = openpyxl.load_workbook(
            io.BytesIO(z.read("sfig4_source_data.xlsx")), read_only=True
        )
    try:
        records = list(wb["sfig4f"].values)[1:]
    finally:
        wb.close()
    roles = defaultdict(list)
    for k, y, _, _, _, role in records:
        roles[k, role].append(y)
    arms = sorted(
        "chr" + str(i) + side
        for i in range(1, 23)
        for side in "pq"
        if side != "p" or i not in (13, 14, 15, 21, 22)
    )
    profile = np.array(
        [np.mean(roles[k, "father"]) - np.mean(roles[k, "mother"]) for k in arms]
    )
    if len(records) != 1571 or not np.isfinite(profile).all():
        raise ValueError("Arm source mismatch")
    with (folder / ASM).open() as f:
        phase = {
            (r["sample_id"], r["haplotype"]): r["phasing"] for r in csv.DictReader(f)
        }
    with (folder / META).open() as f:
        meta = {r["sample_id"]: r for r in csv.DictReader(f)}
    family = Counter(
        r["family_id"] for s, r in meta.items() if phase.get((s, "1")) == "trio"
    )
    alias = {}
    for line in (folder / "all_diploid_alias.txt").read_text().splitlines():
        key, chrom, _ = line.split()
        sample, hap, _ = key.split("#")
        if re.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2])", chrom):
            alias[key] = sample, hap, chrom
    counts = Counter(alias.values())
    data = defaultdict(dict)
    with gzip.open(folder / "all_telos.bed.gz", "rt") as f:
        for line in f:
            key, start, end, strand = line.split()
            if key not in alias or counts[alias[key]] != 1:
                continue
            s, h, c = alias[key]
            if strand not in ("+", "-") or (strand == "-") != (int(start) < 1000000):
                raise ValueError("Unexpected end orientation")
            arm = c + ("p" if strand == "-" else "q")
            if (arm, h) in data[s] or int(end) <= int(start):
                raise ValueError("Ambiguous span")
            data[s][arm, h] = int(end) - int(start)
    groups = defaultdict(list)
    for s, v in sorted(data.items()):
        if s not in meta or meta[s]["tissue"] != "B-Lymphocyte":
            continue
        y = [v.get((k, "1"), np.nan) - v.get((k, "2"), np.nan) for k in arms]
        if np.isfinite(y).sum() < 10:
            continue
        a, b = [phase.get((s, h)) for h in ["1", "2"]]
        fam = meta[s]["family_id"]
        if a == b == "trio":
            groups["all"].append(y)
            if fam not in ("", "N/A", "0", "-") and family[fam] == 1:
                groups["unique"].append(y)
        elif a == b == "hic":
            groups["hic"].append(y)
    return profile, {k: np.asarray(groups[k]) for k in ("unique", "all", "hic")}


def predictions(y, profile, w):
    """Leave out all occurrences of a sample, including bootstrap duplicates."""
    mask = np.isfinite(y)
    denom = mask.sum(1)[:, None]
    q = mask / denom
    z = np.nan_to_num(y)

    # Means per training sample. Compute a second set leaving out each sample.
    def other(v):
        return (w @ v)[:, None] - w * v

    count = w.sum(1, keepdims=True) - w
    if np.any(count <= 1):
        raise ValueError("Insufficient independent training samples")
    mean = other((q * z).sum(1)) / count
    xx = other(q @ profile) / count
    variance = other(q @ (profile**2)) / count - xx**2
    if np.any(variance <= 0):
        raise ValueError("No arm variation")
    beta = (other((q * z) @ profile) / count - xx * mean) / variance
    weight = w[:, :, None]
    # End-specific refit. For a given end weight each observed training
    # sample by the inverse of the number of its eligible ends.
    n = (w @ q)[:, None, :] - weight * q
    total = (w @ (q * z))[:, None, :] - weight * q * z
    end = np.divide(
        total, n, where=n > 1e-9, out=np.broadcast_to(mean[:, :, None], n.shape).copy()
    )
    outputs = {
        "zero": 0,
        "fixed": 448,
        "direct": profile,
        "mean": mean[:, :, None],
        "ends": end,
        "calibrated": mean[:, :, None] + beta[:, :, None] * (profile - xx[:, :, None]),
    }
    return outputs, q, z


def stats(y, profile, w):
    outputs, q, z = predictions(y, profile, w)

    def pool(v):
        return (w * v).sum(1) / w.sum(1)

    report = {"gap": pool((q * z).sum(1)), "positive": pool((q * (z > 0)).sum(1))}
    for centered in (False, True):
        mse = {}
        for k, p in outputs.items():
            e = z - p
            if centered:
                e = e - (q * e).sum(-1, keepdims=True)
            mse[k] = pool((q * e**2).sum(-1))
        tag = "centered_" if centered else ""
        for k, score in mse.items():
            report[tag + "rmse_" + k] = np.sqrt(score)
        for k in ("fixed", "direct", "calibrated"):
            for ref in ("zero", "mean", "ends"):
                report[tag + k + "_vs_" + ref] = 100 * (1 - mse[k] / mse[ref])
    return report


def report(y, profile):
    n = len(y)
    rng = np.random.default_rng(52448)
    point = stats(y, profile, np.ones((1, n)))
    boot = [
        stats(y, profile, rng.multinomial(n, np.ones(n) / n, size=50))
        for _ in range(40)
    ]
    r = {
        k: [
            v.item(),
            *np.percentile(np.concatenate([s[k] for s in boot]), [2.5, 97.5]).tolist(),
        ]
        for k, v in point.items()
    }
    passed = []
    for k in ("fixed", "direct", "calibrated"):
        if (
            r["gap"][1] > 0
            and all(
                r[k + "_vs_" + c][0] >= 1 and r[k + "_vs_" + c][1] > 0
                for c in ("mean", "ends")
            )
            and r["centered_" + k + "_vs_ends"][1] > 0
        ):
            passed.append(k)
    return {
        "samples": n,
        "ends": int(np.isfinite(y).sum()),
        "passed": passed,
        "metrics": r,
    }


def run(folder, download=False):
    if sha256((HERE / "EXTERNAL.md").read_bytes()).hexdigest() != NOTE:
        raise ValueError("Changed plan")
    x, populations = read(folder, download)
    return {"plan": NOTE, **{k: report(y, x) for k, y in populations.items()}}
