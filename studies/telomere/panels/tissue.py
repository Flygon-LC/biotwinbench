"""Sensitivity to tissue preparation with the frozen colorectal rules."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from studies.telomere.panels import arm, colon
from studies.telomere.panels.evaluate import ROOT
from studies.telomere.panels.sources import digest, expr, series, verify

PLAN = "570614f310e88497796b42074fd5987332d43d1b94391aad3c1aa1861ca5d9cf"
FILE = {
    "GSE21510.gz": (
        series("GSE21510"),
        "8db9eb473d4fad3cc91079fe2c27c8f4cf4ec0224a051db38386a5ee1b75a6e0",
    )
}
SIZES = [104, 19, 25]
NAMES = ["microdissected.gz", "bulk.gz", "normal.gz"]


def data(folder, download=False):
    root = verify(folder, download, FILE)
    genes, train, m = arm.data(root, download, panel_only=True)
    lookup = {i: k for i, k in arm.platform(root)[0].items() if k in train}
    path = root / "GSE21510.gz"
    with gzip.open(path, "rt") as f:
        row = next(
            r for r in f if r.startswith('!Sample_characteristics_ch1\t"tissue:')
        )
        labels = np.array([r.strip('"') for r in row.strip().split("\t")[1:]])
    masks = [
        labels == "tissue: " + s
        for s in ["cancer, LCM", "cancer, homogenized", "normal, homogenized"]
    ]
    if [sum(mask) for mask in masks] != SIZES or len(genes) != 6825:
        raise ValueError("coverage")
    tests = [expr(path, lookup, 148, mask) for mask in masks]
    return colon.assemble(genes, train, m, tests, SIZES)


def run(folder, download):
    if digest(ROOT / "TISSUE.md") != PLAN or digest(ROOT / "COLON.md") != colon.PLAN:
        raise ValueError("plan")
    r = colon.report(*data(folder, download), names=NAMES, sizes=SIZES)
    r["plan"] = PLAN
    r["pass"] = r["microdissected"]["pass"]
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--print", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    r = run(args.folder, args.download)
    if args.print:
        print(json.dumps(r, indent=2))
    elif r != json.loads((ROOT / "tissue.json").read_text()):
        raise SystemExit("preparation comparison mismatch")
    else:
        print("Tissue preparation comparison reproduced.")
