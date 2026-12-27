"""Independent standard-library replay of raw order agreement. No fitted models."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

SITES = {
    "Whole Blood",
    "Skin - Sun Exposed (Lower leg)",
    "Skin - Not Sun Exposed (Suprapubic)",
    "Pancreas",
    "Stomach",
    "Lung",
    "Colon - Transverse",
    "Esophagus - Mucosa",
    "Esophagus - Gastroesophageal Junction",
    "Thyroid",
    "Brain - Cerebellum",
    "Kidney - Cortex",
    "Colon - Sigmoid",
    "Nerve - Tibial",
    "Brain - Hippocampus",
}


def audit(folder):
    paths = [folder / "v8.txt", folder / "tissues.csv"]
    for path, digest in zip(
        paths,
        [
            "821bdaff39e7a9a1d166919b3c786724c2b79c2861aeb936a2537a0f59b066f7",
            "d5d041afaa54659833556c13881e395144da59e7fd537127dc17143acbcc85b0",
        ],
        strict=True,
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Source digest")
    with paths[0].open() as f:
        demo = {
            r["SUBJID"]: (r["SEX"], r["AGE"]) for r in csv.DictReader(f, delimiter="\t")
        }
    buckets = defaultdict(dict)
    with paths[1].open() as f:
        for r in csv.DictReader(f):
            tissue = r["TissueSiteDetail"]
            if tissue in SITES:
                key = (tissue, r["Container"])
                buckets[key][r["CollaboratorParticipantID"]] = float(r["TQImean"])
    pairs = defaultdict(list)
    for (_, container), group in buckets.items():
        for i, j in combinations(sorted(group), 2):
            pairs[(i, j)].append((container, group[i] - group[j]))
    result = json.loads(Path(__file__).with_name("crossfit.json").read_text())
    for k in ["all", "age_sex"]:
        stats = []
        count = 0
        for (a, b), signals in pairs.items():
            if k == "age_sex" and demo[a] != demo[b]:
                continue
            products = [x * y for (c, x), (d, y) in combinations(signals, 2) if c != d]
            if products:
                count += len(products)
                stats.append(mean(0.5 if v == 0 else float(v > 0) for v in products))
        r = result[k]
        if (len(stats), count, round(mean(stats), 7)) != (
            r["pairs"],
            r["comparisons"],
            r["concordance"],
        ):
            raise ValueError("Order replay failed")
        print(k, len(stats), count, round(mean(stats), 7))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    audit(p.parse_args().directory)
