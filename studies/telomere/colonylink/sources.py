"""Public colony summaries. Return arrays and aggregate counts only."""

import csv
import gzip
from collections import defaultdict

import numpy as np

from studies.telomere.tissues.sources import verify

CML = "https://raw.githubusercontent.com/nangalialab/CML/099112553558356593f025a453319ab8f36775dc/"
LYM = "https://raw.githubusercontent.com/machadoheather/lymphocyte_somatic_mutation/97ca0dcb0b75ab36324d95438e608a0c3ae60dde/"
A = "per_sample_statistics.n834.csv"
B = "colonyinfo_telo_AX001_KX001_KX002_KX003_TX001_TX002_CB001.txt"
M = "mutcounts_matrix_pcawg_mm_lymph_hsc_sigprofilerOrder.txt"
V = "som2_indel_SNV_allDF_v2.txt.gz"
FILES = {
    A: (
        CML + "data/" + A,
        "213abc739c698127e2504c53c4407667c769d8ac59a2bc54107677789b22a975",
    ),
    B: (
        LYM + "02_mutation_burden_analysis/" + B,
        "4361d14bd48ae2e7c09eff081190355d3929e709a17283c05f0f0b07e8dcbb8a",
    ),
    M: (
        LYM + "data/" + M,
        "eb248b5c44a13ab3a49db104e24c7691d87ce737f6090993e4f462ff31f92adc",
    ),
    V: (
        LYM + "data/" + V,
        "172a9e80933c32909d8483e0b5bf81bef6a4263beb094460d7f69245ece34ad0",
    ),
}
TYPES = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
LABELS = [f"{s}/{a}" for s in TYPES for a in "ACGT"]
FOCAL = LABELS.index("C>T/G")


def audit(folder, labels, mat, total):
    """Verify counts, without using or exporting genomic positions."""
    index = {label: i for i, label in enumerate(labels)}
    raw = np.zeros(len(labels), int)
    classes = np.zeros((len(labels), 6), int)
    lookup = {(s[0], s[2]): i for i, s in enumerate(TYPES)}
    with gzip.open(folder / V, "rt") as f:
        lines = csv.reader(f, delimiter="\t")
        header = next(lines)
        i, j, k = [header.index(key) for key in ["ref", "mut", "sample"]]
        for line in lines:
            if line[k] not in index:
                continue
            a, b = line[i], line[j]
            if len(a) != 1 or len(b) != 1:
                continue
            n = index[line[k]]
            raw[n] += 1
            if (a, b) in lookup:
                classes[n, lookup[a, b]] += 1
    if not np.array_equal(mat.reshape(len(labels), 6, 4).sum(2), classes):
        raise ValueError("Substitution inventory changed")
    return raw == total, {
        "matrix_calls": int(classes.sum()),
        "listed_substitutions": int(raw.sum()),
        "reported_substitutions": int(total.sum()),
        "matched_totals": int((raw == total).sum()),
    }


def contexts(path, labels):
    with path.open() as f:
        rows = csv.reader(f, delimiter="\t")
        cols = next(rows)[1:]
        if len(cols) != len(set(cols)):
            raise ValueError("Duplicate colony")
        ids = [cols.index(label) for label in labels]
        values = {name: np.array(v, int)[ids] for name, *v in rows}
    if len(values) != 96:
        raise ValueError("Invalid context inventory")
    return np.column_stack(
        [
            sum(values[f"{base}[{s}]{a}"] for base in "ACGT")
            for s in TYPES
            for a in "ACGT"
        ]
    )


def load(folder, download=False):
    folder = verify(folder, download, FILES)
    with (folder / A).open() as f:
        a = list(csv.DictReader(f))
    with (folder / B).open() as f:
        b = list(csv.DictReader(f, delimiter="\t"))
    ids = [r["colony"] for r in b]
    if (
        len(set(ids)) != len(b)
        or len(b) != 717
        or len({r["Sample"] for r in a}) != len(a)
        or len(a) != 834
    ):
        raise ValueError("Duplicate or missing sample")
    mat = contexts(folder / M, ids)
    matches, summary = audit(folder, ids, mat, np.array([int(r["Nmut"]) for r in b]))
    if sum("BCR::ABL1" in r["driver3"] for r in a) != 365:
        raise ValueError("Status count")
    return (a, b, mat, matches), summary


def blocks_by_label(raw, study, mode="primary", context=None):
    """Raw columns are coverage, substitutions, CpG count and length."""
    a, b, mat, matches = raw
    blocks = defaultdict(list)
    for i, row in enumerate(a if study == "CML" else b):
        if study == "CML":
            key = (
                row["Patient"],
                row["age_at_sample_exact"],
                row["run_id.uniq"],
                "BCR::ABL1" in row["driver3"],
            )
            depth, total, cpg, length = [
                float(row[k]) for k in ["Seq.X", "nsub_adj", "nsub_ctcpg_adj", "Length"]
            ]
        elif study == "lymphocytes":
            if mode == "matched" and not matches[i]:
                continue
            key = (row["Donor"], row["Tissue"], row["Cell.type2"])
            depth, total, length = [
                float(row[k]) for k in ["meandp", "Nmut_adj_as", "Telomere"]
            ]
            count = mat[i].sum()
            if mode == "raw":
                total = count
            if context is None:
                cpg = total * mat[i, FOCAL] / count
            else:
                cpg = total * (mat[i, context] + 0.5) / (count + 12)
        else:
            raise ValueError("Unknown study")
        if mode == "pooled":
            key = key[:1]
        if mode == "no_state":
            key = key[:-1]
        if mode == "clipped":
            length = np.clip(length, 1000, 15000)
        blocks[key].append([depth, total, cpg, length])
    return blocks


def groups(raw, study, mode="primary", context=None):
    blocks = blocks_by_label(raw, study, mode, context)
    donors = defaultdict(list)
    for key, values in blocks.items():
        if len(values) < 3:
            continue
        x = np.array(values, float)
        if not np.all((x > 0) & np.isfinite(x)):
            raise ValueError("Invalid colony measurement")
        donors[key[0]].append(np.log(x))
    return list(donors.values())
