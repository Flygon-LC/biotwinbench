"""External assay check on public processed abundance tables only."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_panels import arm_fit, expressed, genome_kernel
from studies.telomere.panels import arm
from studies.telomere.panels.evaluate import ROOT, gain
from studies.telomere.panels.sources import GEO, digest, expr, mappings, series, verify

PLAN = "b6b7ae2828edd52f1cd7db9553474671e0f8067bdb1e798d67a146fcf2b68e8f"
PREFIX = GEO + "GSE81nnn/GSE81089/suppl/GSE81089_"
MATRICES = ["FPKM_cufflinks.gz", "readcounts_featurecounts.gz"]
INPUTS = {
    **{k: arm.FILES_ARM[k] for k in ["agilent", "affy", "GSE85047.gz", "gpl570.gz"]},
    "GSE81089.gz": (
        series("GSE81089"),
        "e920af1f4365d9b3caba7a431244f72459ac76f326738164b4bde0fa8bdcd479",
    ),
    "symbols.gz": (
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/wgEncodeGencodeAttrsV19.txt.gz",
        "d464efa58f6b72f0fcfea646addfe121c9b79a93cc1c02148562a841e492c941",
    ),
    MATRICES[0]: (
        PREFIX + "FPKM_cufflinks.tsv.gz",
        "cbeae4f473d4d41724e3089510e788d508915ae70336e8f230997df20a720ffc",
    ),
    MATRICES[1]: (
        PREFIX + "readcounts_featurecounts.tsv.gz",
        "4f296082eb305adc71ede1836ffe2166cffca65cde881bbf4da223b7cff89425",
    ),
}


def available(root):
    labels = defaultdict(set)
    with gzip.open(root / "symbols.gz", "rt") as f:
        for line in f:
            i, g, *_ = line.split("\t", 2)
            labels[i.split(".")[0]].add(g)
    names = {i: next(iter(s)) for i, s in labels.items() if len(s) == 1}
    with gzip.open(root / "GSE81089.gz", "rt") as f:
        fields = {
            r[0]: r[1:]
            for r in csv.reader(f, delimiter="\t")
            if r and r[0] in ["!Sample_title", "!Sample_source_name_ch1"]
        }
    keys = [k.split("_")[-1] for k in fields["!Sample_title"]]
    tumor = dict(zip(keys, fields["!Sample_source_name_ch1"], strict=True))
    if len(tumor) != 218 or any(
        s != {"T": "Human NSCLC tissue", "N": "Human non-malignant tissue"}[k[-1]]
        for k, s in tumor.items()
    ):
        raise ValueError("tissue alignment")
    return names, tumor


def grouped(x, genes, mask):
    x = x[:, mask]
    use = np.ptp(x, axis=1) > 0
    x = rankdata(x[use], axis=1)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    ids, ix = np.unique(np.array(genes)[use], return_inverse=True)
    total = np.zeros((len(ids), x.shape[1]))
    np.add.at(total, ix, x)
    sd = total.std(1)
    valid = sd > 1e-9
    return dict(zip(ids[valid].tolist(), total[valid] / sd[valid, None], strict=True))


def read(path, names, tumor, counts):
    symbols = []
    rows = []
    total = np.zeros(len(tumor))
    with gzip.open(path, "rt") as f:
        keys = [k.split("_")[0] for k in next(f).strip().split("\t")[1:]]
        if len(keys) != len(tumor) or set(keys) != set(tumor):
            raise ValueError("samples")
        flag = np.array([k.endswith("T") for k in keys])
        for line in f:
            i, rest = line.strip().split("\t", 1)
            if i == "TC%":
                continue
            row = np.fromstring(rest, sep="\t")
            if not counts and len(row) == len(tumor) and row.min() < 0:
                continue
            if len(row) != len(tumor) or not np.isfinite(row).all() or row.min() < 0:
                raise ValueError("counts")
            total += row
            if i in names:
                symbols.append(names[i])
                rows.append(row)
    x = np.stack(rows)
    if counts:
        x /= total
    return [grouped(x, symbols, mask) for mask in [flag, ~flag]]


def data(root, download):
    root = verify(root, download, INPUTS)
    names, tumor = available(root)
    train = expr(root / "GSE85047.gz", mappings(root)[1], 283)
    _, m = arm.platform(root)
    names = {k: g for k, g in names.items() if g in train and g in m}
    tests = [read(root / file, names, tumor, i == 1) for i, file in enumerate(MATRICES)]
    return train, m, tests


def pack(train, m, groups):
    genes = sorted(
        set.intersection(set(train), set(m), *(set(d) for d in groups))
        - set(arm.TARGETS)
    )
    loc = [m[k] for k in arm.TARGETS]
    ix = [np.where(np.array([m[g] for g in genes]) == a)[0] for a in loc]
    if min(map(len, ix)) < 3:
        raise ValueError("missing arm")
    return [expressed(train, genes), expressed(train, arm.TARGETS)], ix, loc, genes


def other_panels(x, y, z, t, ix, n=199):
    # Holding the original targets out throughout, remove each random panel
    # exactly from the global and corresponding arm Gram matrices.
    global_k = genome_kernel(x, z)
    local = [genome_kernel(x[:, s], z[:, s]) for s in ix]

    def drop(k, count, a, b):
        small = genome_kernel(a, b)
        m = a.shape[1]
        return tuple(
            (v * count - q * m) / (count - m) for v, q in zip(k, small, strict=True)
        )

    def assess(a, b, base, k):
        ref = arm_fit(base, base, a, 1.0, 0.0)
        p = np.column_stack(
            [arm_fit(base, g, a[:, j], 1.0, 1.0) for j, g in enumerate(k)]
        )
        return gain(np.mean((p - b) ** 2), np.mean((ref - b) ** 2))

    rng = np.random.default_rng(4660)
    actual = assess(y, t, global_k, local)
    null = []
    for _ in range(n):
        sel = [rng.choice(v) for v in ix]
        a, b = x[:, sel], z[:, sel]
        base = drop(global_k, x.shape[1], a, b)
        other = [drop(k, len(ix[j]), a[:, [j]], b[:, [j]]) for j, k in enumerate(local)]
        null.append(assess(a, b, base, other))
    return {
        "gain": actual,
        "n": n,
        "median": np.median(null),
        "p95": np.quantile(null, 0.95),
        "at_least": int(np.sum(null >= actual)),
        "pass": bool(actual > np.quantile(null, 0.95)),
    }


def evaluate(folder, download):
    if digest(ROOT / "SEQUENCE.md") != PLAN or digest(ROOT / "ARM.md") != arm.PLAN:
        raise ValueError("plan")
    train, m, tests = data(folder, download)
    out = {"plan": PLAN}
    for i, group in enumerate(["tumor", "adjacent"]):
        batches = [d[i] for d in tests]
        if i:
            batches.extend([d[0] for d in tests])
        (x, y), ix, loc, genes = pack(train, m, batches)
        z, t = [
            np.vstack([expressed(d, k) for d in batches[:2]])
            for k in (genes, arm.TARGETS)
        ]
        u, v = np.split(np.arange(len(t)), 2)
        out[group] = arm.compare(x, y, z, t, ix, loc, {"fpkm": u, "counts": v})
        if not i:
            out["specificity"] = other_panels(x, y, z[u], t[u], ix)
    out["pass"] = (
        out["tumor"]["fpkm"]["pass"] and out["tumor"]["counts"]["all"]["gain"] > 0
    )
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: float(f"{float(x):.8g}")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--print", action="store_true")
    args = p.parse_args()
    r = evaluate(args.folder, args.download)
    if args.print:
        print(json.dumps(r, indent=2))
    elif r != json.loads((ROOT / "sequence.json").read_text()):
        raise SystemExit("sequencing mismatch")
    else:
        print("Sequencing and target specificity reproduced.")
