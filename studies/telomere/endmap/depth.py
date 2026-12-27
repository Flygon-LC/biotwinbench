"""Audit sampling depth with published length distributions only."""

import argparse
import hashlib
import json
import struct
import urllib.request
import zlib
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import consensus
from studies.telomere.inheritance.evaluate import clean

from .paired import rank
from .sources import ARMS, HERE, TABLES, read_table
from .transfer import load

PLAN = "b585d5d5275733dfe87b5bb7596a3b8ff0b48fd56492ce7dafe9ecf7266612aa"
ARCHIVE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM10_ESM.zip"
BLOCKS = [
    (
        "5c",
        121168282,
        18027494,
        "b2d8ee3bc838d17a592802c1a001e2b14cff18845b3656ade2b7dc25505577db",
        "1a36e9e000b7ec624b5d5c81af389c59ad24b787dbd07582a50df40203e55af6",
    ),
    (
        "6d",
        219870279,
        1633513,
        "74895ab5ab76088d51f0ab4fbacd5336e9d7f6cbeff41dc58c26f3355182ca59",
        "e7b86636e14ada4b9dad903f5139c00167e7a9a787ec91d7c7d0eb7c8c31ca7c",
    ),
]


def fetch(directory, block, download):
    label, offset, n, raw_hash, digest = block
    file = directory / f"Supplementary  Fig. {label[0]}.xlsx"
    if not file.exists() and download:
        size = n + 240
        req = urllib.request.Request(
            ARCHIVE, headers={"Range": f"bytes={offset}-{offset + size - 1}"}
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            if response.status != 206:
                raise ValueError("Expected requested range")
            data = response.read(size + 1)
        if hashlib.sha256(data).hexdigest() != raw_hash:
            raise ValueError("Unexpected range")
        start = 30 + sum(struct.unpack("<HH", data[26:30]))
        book = zlib.decompress(data[start : start + n], -15)
        if hashlib.sha256(book).hexdigest() != digest:
            raise ValueError("Unexpected workbook")
        with file.open("xb") as f:
            f.write(book)
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError("Workbook mismatch")
    return file


def observations(file, label, table):
    import openpyxl

    groups = defaultdict(list)
    book = openpyxl.load_workbook(file, read_only=True, data_only=True)
    try:
        rows = book["Supplementary Fig. " + label].iter_rows(
            min_col=3, values_only=True
        )
        if next(rows) != (
            "cell_line",
            "cell_type",
            "age",
            "chromosomes",
            "arm",
            "telomere_len",
        ):
            raise ValueError("Unexpected columns")
        for sample, _, _, chrom, arm, value in rows:
            groups[str(sample), chrom + arm.lower()].append(value)
    finally:
        book.close()
    if len(groups) != len(table) * len(ARMS):
        raise ValueError("Wrong cell count")
    for (name, _), arms in table.items():
        for a, (n, mean, median) in arms.items():
            vals = np.asarray(groups[name, a], dtype=float)
            if (
                len(vals) != n
                or not np.isfinite(vals).all()
                or abs(vals.mean() - mean) > 1e-6
                or np.median(vals) != median
            ):
                raise ValueError("Published summaries disagree")
            groups[name, a] = vals
    return groups


def thin(values, rng, repeats=2000):
    if len(values) < 20:
        raise ValueError("Insufficient reads")
    order = np.argpartition(rng.random((repeats, len(values))), 19, axis=1)[:, :20]
    # Randomize the first and second halves too. Partition alone biases the split.
    return values[rng.permuted(order, axis=1)]


def ranking(x):
    d = x[..., None] - x[..., None, :]
    return np.mean((d > 0) + 0.5 * (d == 0), axis=-1)


def correlation(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return np.sum(x * y, axis=-1) / np.sqrt(
        np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1)
    )


def correction(profile, values):
    means = np.array([v.mean() for v in values])
    noise = np.mean([np.var(v, ddof=1) / len(v) for v in values])
    ratio = 1 - noise / np.var(means, ddof=1)
    raw = correlation(profile, means)
    return raw, raw / np.sqrt(ratio) if ratio > 0 else np.nan, ratio


def study(directory, download=False):
    if hashlib.sha256((HERE / "DEPTH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Depth plan changed")
    _, ranks, ids, _ = load(directory)
    data = [read_table(directory / t) for t in TABLES]
    obs = [
        observations(fetch(directory, b, download), b[0], t)
        for b, t in zip(BLOCKS, data, strict=True)
    ]
    rng = np.random.default_rng(2163)
    output = defaultdict(list)
    counts = []
    for key in data[1]:
        mask = [min(t[key][ARMS[i]][0] for t in data) >= 20 for i in ids]
        names = [ARMS[i] for i in ids[mask]]
        counts.append(len(names))
        ref = consensus(np.column_stack([rank(r) for r in ranks[mask].T]))
        profile = rank(ref)
        for groups in obs:
            values = [groups[key[0], name] for name in names]
            draws = np.stack([thin(v, rng) for v in values], axis=1)
            for f in (np.mean, np.median):
                original = np.array([f(v) for v in values])
                output[f.__name__ + "_full"].append(
                    correlation(profile, rank(original))
                )
                output[f.__name__ + "_20"].append(
                    correlation(profile, ranking(f(draws, axis=2)))
                )
            output["split"].append(
                correlation(
                    ranking(draws[:, :, :10].mean(-1)),
                    ranking(draws[:, :, 10:].mean(-1)),
                )
            )
            for k, val in zip(
                ("raw", "corrected", "signal_fraction"),
                correction(ref, values),
                strict=True,
            ):
                output[k].append(val)
    result = {"plan": PLAN, "pairs": len(counts), "matched_ends": sum(counts)}
    for k, v in output.items():
        a, b = np.array(v).reshape(len(counts), 2, -1).transpose(1, 0, 2)
        if not np.isfinite([a, b]).all():
            result[k] = None
            continue
        d = (a - b).mean(axis=1)
        flips = np.array(list(product([-1, 1], repeat=len(d))))
        result[k] = {
            "fibroblast": a.mean(),
            "ipsc": b.mean(),
            "gap": d.mean(),
            "wins": int(sum(d > 0)),
            "swap_p": np.mean(abs(flips @ d) >= abs(d.sum()) - 1.0e-12),
        }
        if a.shape[1] > 1:
            result[k]["conditional_range"] = np.percentile(
                (a - b).mean(axis=0), [2.5, 97.5]
            ).tolist()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    body = (
        json.dumps(clean(study(opt.directory, opt.download)), indent=2, allow_nan=False)
        + "\n"
    )
    dest = HERE / "depth.json"
    if opt.check:
        if dest.read_text() != body:
            raise SystemExit("Depth results changed")
        print("Sampling audit matches.")
    else:
        dest.write_text(body)
