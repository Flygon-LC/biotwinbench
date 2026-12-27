"""Test the same prediction against additional paired RNA sequencing cohorts."""

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evaluate import (
    GENES,
    HERE,
    analyze,
    errors,
    gains,
    load,
    panel,
    replacement,
    rounded,
    summaries,
)
from .sources import verify

FP = "GSE124535_HCC.RNA-seq.35.samples.fpkm.txt.gz"
RC = "GSE144269_RSEM_GeneCounts.txt.gz"
PINS = {
    FP: "d89057532dc1e766b23f88d7a69575047bbe1e959e234fbe55a2e689eedf2b56",
    RC: "03ebb0e3b6bb01301272ca87b5de5bcc71c8cce2d05b7ca48c27cb2cdb6e74c6",
    "GSE124535_series_matrix.txt.gz": "b38f3760685f18c97dfe7571c33837ea5fe2661db822ca97c941d4878bb0352b",
    "GSE144269_series_matrix.txt.gz": "cccc73f13f21c57869b8ad6a861db7d571f3c2a2a105ed6acd33fb94726053ff",
}


def align(titles, tissues, cols, counts):
    links = defaultdict(dict)
    if len(set(cols)) != len(cols) or len(cols) != len(titles):
        raise ValueError("Sample count")
    for title, tissue in zip(titles, tissues, strict=True):
        if counts:
            person, side, sample = re.fullmatch(
                r"pat (\d+) (tumor|non-tumor) \[(.+)\]", title
            ).groups()
            if tissue != "tumor/non-tumor: " + side:
                raise ValueError("Label mismatch")
            normal = side == "non-tumor"
        else:
            person, kind = re.fullmatch(r"L(\d+)(P|T)", title).groups()
            sample = title
            normal = kind == "P"
            if tissue != ("tissue: non-tumor" if normal else "tissue: HCC"):
                raise ValueError("Label mismatch")
        if normal in links[person]:
            raise ValueError("Ambiguous pairing")
        links[person][normal] = cols.index(sample)
    idx = np.array([[v[False], v[True]] for v in links.values()])
    if len(idx) < 30 or sorted(idx.flatten()) != list(range(len(cols))):
        raise ValueError("Missing pair")
    return idx


def matrix(folder, name):
    counts = name == RC
    with gzip.open(folder / (name.split("_")[0] + "_series_matrix.txt.gz"), "rt") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!Sample_title":
                titles = row[1:]
            if row[0] == "!Sample_characteristics_ch1" and row[1].startswith(
                ("tissue:", "tumor/non-tumor:")
            ):
                tissues = row[1:]
                break
    genes = {}
    symbols = Counter()
    start = 1 if counts else 4
    with gzip.open(folder / name, "rt") as f:
        r = csv.reader(f, delimiter="\t")
        cols = next(r)[start:]
        idx = align(titles, tissues, cols, counts)
        size = np.zeros(len(cols))
        for row in r:
            k = row[0].split("|")[-1] if counts else row[1]
            z = np.array(row[start:], float)
            if len(z) != len(cols) or not np.isfinite(z).all() or min(z) < 0:
                raise ValueError("Invalid expression")
            size += z
            symbols[k] += 1
            genes[k] = z
    if min(size) <= 0:
        raise ValueError("Empty library")
    return {
        k: (v / size if counts else v)[idx]
        for k, v in genes.items()
        if symbols[k] == 1 and k
    }


def deletion(x, y, poly):
    fixed = panel(summaries(x), poly)
    d = [
        gains(errors(fixed, panel(summaries(np.delete(y, i, axis=0)), poly)))["context"]
        for i in range(len(y))
    ]
    return [min(d), max(d)]


def run(folder):
    cohorts, data, _ = load(folder)
    result = {
        "plans": {
            name: sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("REPLICATION.md", "SEQUENCING.md")
        }
    }
    for k, f in enumerate([None, None, FP, RC]):
        label = ["Singapore", "TCGA", "GSE124535", "GSE144269"][k]
        result[label] = {}
        if f:
            c = matrix(folder, f)
            y = np.stack([c[g] for g in GENES], axis=2)
            count, draws, (src, dst) = replacement([cohorts[0], c])
            result[label]["common_symbols"] = count
        else:
            y = data[k + 1]
        for poly, task in enumerate(["shelterin", "polymerase"]):
            entry = analyze(data[0], y, poly, draws, src, dst) if f else {}
            entry["deletion"] = deletion(data[0], y, poly)
            result[label][task] = entry
            print(label, task, entry.get("gain"), entry["deletion"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    verify(args.folder)
    verify(args.folder, args.download, PINS)
    s = (
        json.dumps(rounded(run(args.folder)), sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    dest = HERE / "replication.json"
    if args.check:
        if s != dest.read_text():
            raise ValueError("Replication mismatch")
    else:
        dest.write_text(s)
