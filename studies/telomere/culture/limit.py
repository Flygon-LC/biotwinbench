"""An optimistic fixed-background envelope, replayed on three observed proxies."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evaluate import HERE, TRANSFER, m
from .inputs import RAW, READS, files, get, measures, mutations, summary

PLAN = "72e3687123d1c8d342ac8aab92c2d013175e545c5764aa1881e5b55875f05be1"
UW = READS.split("centered_reads_")[0]
EXTRA = {
    "meta.csv": (
        RAW
        + "human-pangenomics/hprc_intermediate_assembly/bdc282f9b0c3bcfd41c85b7f09e98a3dd02804ea/data_tables/sample/hprc_release2_sample_metadata.csv",
        "16503c78a616e34e1b1e529baa0d44460c4735020569725c30ebdc5897f68112",
    ),
    "alias.txt": (
        UW + "all_diploid_alias.txt",
        "cc9c6c1b5a988a6aa070b56c09f1e4079c1a0cb6fe246d5a9a1818e71e7b20a9",
    ),
    "all_telos.bed.gz": (
        UW + "all_telos.bed.gz",
        "ed0f40ae9b7ab3efaf4601bb8e376b01bea5346d8cc19deb7a17603e0096b860",
    ),
}
GRID = (0.0, 0.5, 1.0, 1.82, TRANSFER, 2.177)


def assembly(folder, roster, download):
    for name, (url, h) in EXTRA.items():
        get(folder / name, url, download, h)
    with (folder / "meta.csv").open() as f:
        meta = {r["sample_id"]: r for r in csv.DictReader(f)}
    if any(meta[r[0]]["tissue"] != "B-Lymphocyte" for r in roster):
        raise ValueError("Tissue")
    fam = [meta[v[0]]["family_id"] for v in roster]
    known = np.array(
        [h not in ("", "NA", "0", "-", "N/A") and fam.count(h) == 1 for h in fam]
    )
    alias = {}
    for row in (folder / "alias.txt").read_text().splitlines():
        key, c, _ = row.split()
        ident, h, _ = key.split("#")
        if c in {f"chr{i}" for i in range(1, 23)} and h in ("1", "2"):
            alias[key] = (ident, h, int(c[3:]))
    n = Counter(alias.values())
    bp = defaultdict(dict)
    with gzip.open(folder / "all_telos.bed.gz", "rt") as f:
        for line in f:
            key, a, b, strand = line.split()
            if key not in alias or n[alias[key]] != 1:
                continue
            ident, h, chrom = alias[key]
            if strand == "-" and chrom in (13, 14, 15, 21, 22):
                continue
            loc = (h, chrom, strand)
            if (
                loc in bp[ident]
                or not int(b) > int(a)
                or (strand == "-") != (int(a) < 1000000)
            ):
                raise ValueError("Ambiguous assembly")
            bp[ident][loc] = int(b) - int(a)
    return np.array(
        [
            np.log(np.median(list(bp[r[0]].values())))
            if len(bp[r[0]]) >= 20
            else np.nan
            for r in roster
        ]
    ), known


def half_spans(data, rng):
    ends = defaultdict(list)
    for k, b, _ in data:
        ends[k].append(b)
    # Random order within each end, batched by coverage.
    groups = defaultdict(list)
    for v in ends.values():
        if len(v) >= 5:
            groups[len(v)].append(v)
    halves = []
    for n, group in groups.items():
        x = np.asarray(group)
        order = np.argsort(rng.random((100, len(x), n)), axis=2)
        y = np.take_along_axis(x[None, :, :], order, axis=2)
        halves.append(
            np.stack(
                [
                    np.median(y[:, :, : n // 2], axis=2),
                    np.median(y[:, :, n // 2 :], axis=2),
                ]
            )
        )
    return np.log(np.median(np.concatenate(halves, axis=2), axis=2))


def corr(y, x):
    return float(np.corrcoef(y, x)[0, 1])


def read_all(folder, download):
    folder = Path(folder).expanduser().resolve()
    roster, paths = files(folder, download)
    asm, known = assembly(folder, roster, download)
    counts, clean, mat = mutations(folder, roster)
    rng = np.random.default_rng(6193)
    aa = []
    w = []
    half = []
    ids = []
    for i, path in enumerate(paths):
        with gzip.open(path, "rb") as f:
            next(f, None)
            raw = measures(f)
        s = summary(raw)
        if s is None:
            continue
        aa.append(s)
        w.append(summary(raw, True))
        half.append(half_spans(raw, rng))
        ids.append(i)
    counts = counts[ids].astype(int)
    p = m.mixture(mat, counts)[:, 2]
    strict = m.mixture(mat, clean[ids])[:, 2]
    pair = []
    for _ in range(100):
        left = np.array(
            [rng.multivariate_hypergeometric(c, c.sum() // 2) for c in counts]
        )
        pair.append(
            corr(m.mixture(mat, left)[:, 2], m.mixture(mat, counts - left)[:, 2])
        )
    t1, t2 = np.stack(half, axis=2)
    rep = {
        k: np.percentile(vals, [0, 50, 100]).tolist()
        for k, vals in [
            ("calls", pair),
            ("reads", [corr(u, v) for u, v in zip(t1, t2, strict=True)]),
        ]
    }

    def matrix(a):
        v = np.array(a)
        return np.column_stack(
            [[roster[i][3] for i in ids], np.log(counts.sum(1)), v[:, 2:]]
        ), v[:, 0]

    x, y = matrix(aa)
    xw, yw = matrix(w)
    ok = np.isfinite(asm[ids])
    k = known[ids]
    return (
        {
            "primary": (x, y, p),
            "window": (xw, yw, p),
            "assembly": (x[ok], asm[ids][ok], p[ok]),
            "family": (x[k], y[k], p[k]),
            "alleles": (x, y, strict),
        },
        rep,
        corr(asm[ids][ok], y[ok]),
    )


def residuals(x, y, p, w):
    z = np.column_stack((np.ones(len(y)), x))
    data = np.column_stack((y, p))
    u = np.sqrt(w[:, None])
    return (data - z @ np.linalg.lstsq(z * u, data * u, rcond=None)[0]).T


def curve(a, b, w, baseline):
    a2, ab, b2 = [float(w @ v / baseline) for v in [a * a, a * b, b * b]]
    disc = ab * ab - b2 * (a2 - 1)
    if b2 <= 0 or disc < -1e-8:
        raise ValueError("No finite interval")
    delta = np.sqrt(max(disc, 0)) / b2
    return {
        "ratio": [a2, -2 * ab, b2],
        "low": float(ab / b2 - delta),
        "high": float(ab / b2 + delta),
        "best": float(ab / b2),
    }


def ratio(c, t):
    a, b, d = c["ratio"]
    return a + b * t + d * t * t


def optimistic(x, y, p, f, w):
    base = m.predict(x, y, f, counts=w)[0]
    a, b = residuals(x, y, p, w)
    return curve(a, b, w, w @ (y - base) ** 2), base


def direct_path(x, y, p, f):
    # Independent augmented least squares instead of a Gram eigensystem.
    def fit(train, test):
        z = x - x[train].mean(0)
        sd = x[train].std(0)
        z = np.divide(z, sd, out=np.zeros_like(z), where=sd > 1e-10)
        both = np.column_stack([y, p])
        center = both[train].mean(0)
        h = z[train] / train.sum() ** 0.5
        vec = (both[train] - center) / train.sum() ** 0.5
        out = [np.tile(center, (test.sum(), 1))]
        for penalty in m.PENALTIES:
            coef = np.linalg.lstsq(
                np.vstack([h, np.sqrt(penalty) * np.eye(h.shape[1])]),
                np.vstack([vec, np.zeros((h.shape[1], 2))]),
                rcond=None,
            )[0]
            out.append(center + z[test] @ coef)
        return np.stack(out, axis=1)

    pred = np.zeros((len(y), 2))
    for j in range(5):
        test = f.outer == j
        losses = np.zeros(7)
        for k in range(5):
            held = f.inner[j] == k
            losses += np.sum(
                (fit(~held & ~test, held)[:, :, 0] - y[held, None]) ** 2, axis=0
            )
        pred[test] = fit(~test, test)[:, losses.argmin()]
    return y - pred[:, 0], p - pred[:, 1]


def audit(x, y, p, boot):
    f = m.Splits.create(len(y))
    w = np.ones(len(y))
    c, base = optimistic(x, y, p, f, w)
    a, b = direct_path(x, y, p, f)
    np.testing.assert_allclose(a, y - base, atol=1e-8)
    denom = w @ (a * a)
    cv = curve(a, b, w, denom)
    z = np.column_stack((np.ones(len(y)), x))
    for t in GRID:
        left = y - t * p
        raw = left - z @ np.linalg.lstsq(z, left, rcond=None)[0]
        np.testing.assert_allclose(ratio(c, t), raw @ raw / denom, atol=1e-9)
        np.testing.assert_allclose(
            ratio(cv, t), (a - t * b) @ (a - t * b) / denom, atol=1e-9
        )
    fixed = m.predict(x, y, f, shift=p * TRANSFER)[0]
    out = {
        "n": len(y),
        "hindsight": c,
        "frozen": cv,
        "raw": corr(y, p),
        "adjusted": corr(*residuals(x, y, p, w)),
        "retuned": m.gain(y, base, fixed),
    }
    if boot:
        rng = np.random.default_rng(6194)
        draws = []
        for _ in range(500):
            counts = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
            d, _ = optimistic(x, y, p, f, counts)
            draws.append([d["high"], 100 * (ratio(d, 1.82) - 1)])
        out["interval"] = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    return out


def build(folder, download=False, progress=False):
    if sha256((HERE / "LIMIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data, rep, agree = read_all(folder, download)
    d = {"plan": PLAN, "repeatability": rep, "agreement": agree}
    for label, values in data.items():
        d[label] = audit(*values, label in ("primary", "window", "assembly"))
        if progress:
            print(label, d[label], flush=True)
    return d


if __name__ == "__main__":
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
