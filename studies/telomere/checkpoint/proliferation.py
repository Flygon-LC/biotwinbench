"""Test marker forecasts against a different study and a different assay."""

import argparse
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_proliferation import (
    GRID,
    best,
    combine,
    forecast,
    gram,
    press,
)
from studies.telomere.interval.sources import (
    FILES,
    PLATFORMS,
    aggregate,
    annotations,
    matrix,
    pairs,
    verify,
)

from .evaluate import ROOT, rounded
from .sources import digest

CYCLE = ["MKI67", "AURKA", "TOP2A", "PCNA", "MCM2", "BIRC5", "CCNB1", "MYBL2"]
ER = ["ESR1", "PGR", "BCL2", "SCUBE2"]
COPY = ["POLE", "POLE2", "POLD1", "POLD2", "MSH2", "MSH6", "MLH1"]
OMIT = ["ATRX", "ACD", "DAXX", "BLM", "BRCA1", "POLE", "POLD1", "TERT", "FANCM"]
PLAN = "bc0a17450d92728e9e7e067e2f44c8979f2494f5c83e5fc4d87d97aabeb55f28"


def protein(path, idx):
    rows = {}
    with gzip.open(path, "rt") as f:
        for v in csv.reader(f, delimiter="\t"):
            if not v:
                continue
            if v[0] == "ID_REF":
                break
            if v[0] == "!Sample_characteristics_ch2" and v[1].startswith(
                ("bl  ki67:", "eot ki67:")
            ):
                key = v[1].split(":")[0]
                col = np.array([s.split(": ")[1] for s in v[1:]])
                if not np.array_equal(col[idx[0]], col[idx[1]]):
                    raise ValueError("discordant pair metadata")
                rows[key] = np.array(
                    [
                        float(s[:-1]) if re.fullmatch(r"\d+(?:\.\d+)?%", s) else np.nan
                        for s in col[idx[0]]
                    ]
                )
    return np.stack([rows["bl  ki67"], rows["eot ki67"]], 1)


def load(folder, download):
    names = ["105777", "153470", "87411"]
    wanted = [f"GSE{n}.gz" for n in names] + ["GPL10558.gz", "GPL13376", "GPL6480.gz"]
    verify(folder, download, {k: FILES[k] for k in wanted})
    with gzip.open(folder / "GPL10558.gz", "rt", encoding="latin1") as f:
        tel = {
            v[2]
            for l in f
            if len(v := l.split("\t")) >= 17 and "telomer" in v[16].lower()
        }
    co = []
    for series in names:
        lookup, loc = annotations(folder, PLATFORMS[series])
        if series == "105777":
            coords = loc
        path = folder / f"GSE{series}.gz"
        keys, symbols, data = matrix(path, series, lookup)
        group, idx = next(pairs(keys))
        if group != ("train" if series == "105777" else series):
            raise ValueError(group)
        co.append(aggregate(symbols, data, idx, ["MKI67"]))
        if series == "87411":
            ihc = protein(path, idx)
    genes = sorted(set.intersection(set(coords), *(set(x) for x, _ in co)))
    initial = np.vstack([np.column_stack([x[g] for g in genes]) for x, _ in co])
    seen = np.isfinite(co[2][0]["MKI67"])
    tel = sorted((set(genes) & tel) - set(OMIT + ER + CYCLE + COPY))
    if not set(CYCLE + ER + COPY) <= set(genes):
        raise ValueError("panel coverage")
    return (
        genes,
        tel,
        np.nan_to_num(initial),
        co[0][1]["MKI67"],
        co[1][1]["MKI67"],
        ihc,
        seen,
    )


def rank(x):
    r = rankdata(x, axis=-1)
    r -= r.mean(-1, keepdims=True)
    sd = r.std(-1, keepdims=True)
    return r / np.where(sd > 0, sd, 1.0)


def mse(x, y):
    return np.mean((rank(x) - rank(y)) ** 2, axis=-1)


def pct(a, b):
    return 100 * (1 - b / a)


def interval(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def calibrated(start, y, x=None):
    z = np.column_stack((np.ones(len(y)), np.log1p(start)))
    if x is not None:
        z = np.column_stack([z, x])
    outcome = np.log1p(y)
    errors = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        coef = np.linalg.lstsq(z[mask], outcome[mask], rcond=None)[0]
        errors.append(outcome[i] - z[i] @ coef)
    return np.mean(np.square(errors))


def run(folder, download):
    if digest(ROOT / "PROLIFERATION.md") != PLAN:
        raise ValueError("plan")
    genes, tel, x, y, rna, ihc, seen = load(folder, download)
    n = len(y)

    def k(items):
        return gram(x, n, [genes.index(g) for g in items])

    a, b = k(tel), k(COPY)
    blocks = {
        "start": k(["MKI67"]),
        "cycle": k(CYCLE),
        "whole": gram(x, n, np.arange(len(genes))),
        "receptor": k(ER),
        "panels": a + b,
        "link": a * b,
        "curve": a * a + b * b,
    }
    w = best(blocks, y)
    print(n, len(genes), len(tel), w, flush=True)
    kernels = {m: combine(blocks, c) for m, c in w.items()}
    pred = {m: forecast(block, y) for m, block in kernels.items()}
    rng = np.random.default_rng(4811)
    draws = rng.integers(n, size=(500, n))
    sampled = {
        m: np.array([forecast(block, y, idx) for idx in draws])
        for m, block in kernels.items()
    }

    def report(index, outcome, base=None):
        fit = {m: v[index] for m, v in pred.items()}
        if base is not None:
            fit["protein"] = base
        else:
            fit["persistence"] = x[n:][index, genes.index("MKI67")]
        errors = {m: mse(v, outcome) for m, v in fit.items()}
        tests = {}
        si = rng.integers(len(index), size=(2000, len(index)))
        ti = rng.integers(len(index), size=(500, len(index)))
        fixed = {m: mse(v[si], outcome[si]) for m, v in fit.items()}
        refit = {
            m: mse(np.take_along_axis(v[:, index], ti, 1), outcome[ti])
            for m, v in sampled.items()
        }
        for m, c in [
            ("panels", "control"),
            ("link", "panels"),
            ("both", "curve"),
            ("control", "minus_receptor"),
        ]:
            tests[m] = {
                "reference": c,
                "gain": pct(errors[c], errors[m]),
                "interval": interval(pct(fixed[c], fixed[m])),
                "refit": interval(pct(refit[c], refit[m])),
            }
        result = {"n": len(index), "mse": errors, "tests": tests}
        if base is not None:
            result["calibration"] = {
                m: calibrated(base, outcome, v if m != "protein" else None)
                for m, v in fit.items()
            }
        return result

    j = np.flatnonzero(np.isfinite(ihc).all(1))
    h = j[seen[j]]
    reports = {
        "stain": report(len(rna) + h, ihc[h, 1], ihc[h, 0]),
        "all_exact": report(len(rna) + j, ihc[j, 1], ihc[j, 0]),
        "rna": report(np.arange(len(rna)), rna),
    }
    # Fix the original reference terms for both the real and random extra panels.
    pool = np.array(
        [i for i, g in enumerate(genes) if g not in set(tel + COPY + CYCLE + ER)]
    )

    def restricted(panel):
        score = [
            np.mean(press(kernels["control"][:n] + v * panel[:n], y) ** 2) for v in GRID
        ]
        est = forecast(kernels["control"] + GRID[np.argmin(score)] * panel, y)
        return np.array([mse(est[len(rna) + h], ihc[h, 1]), mse(est[: len(rna)], rna)])

    actual = restricted(a + b)
    nulls = []
    for _ in range(99):
        idx = rng.choice(pool, len(tel) + len(COPY), replace=False)
        nulls.append(
            restricted(gram(x, n, idx[: len(tel)]) + gram(x, n, idx[len(tel) :]))
        )
    return rounded(
        {
            "n": n,
            "p": len(genes),
            "telomere": len(tel),
            "weights": w,
            "reports": reports,
            "specificity": {
                "order": ["stain", "rna"],
                "loss": actual.tolist(),
                "as_good": np.sum(np.array(nulls) <= actual + 1.0e-12, axis=0).tolist(),
            },
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    s = json.dumps(run(a.folder, a.download), indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.write_text(s)
    elif s != (ROOT / "proliferation.json").read_text():
        raise ValueError("forecast changed")
    else:
        print("Proliferation forecasts reproduced")


if __name__ == "__main__":
    main()
