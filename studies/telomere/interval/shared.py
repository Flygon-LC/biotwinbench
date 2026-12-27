"""Exploratory pooled rule with out-of-fold feature generation."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_interval import (
    neighborhood_matrix,
    shared_features,
)

from .evaluate import GROUPS, ROOT, bounds, rounded
from .sources import (
    FILES,
    aggregate,
    annotations,
    digest,
    matrix,
    pairs,
    read,
    source,
    verify,
)

PLAN = "8f9647bd4bb47f15e2a433eaaeeefddbcf9be103c7a95a30215ec52db02d6de3"
EXTRA = {
    "GSE31161.gz": (
        source("GSE31161.gz"),
        "d98c554fd01aa88ab14c0b542e5fac3db5840b68a813386236b7e80d3136a47c",
    ),
    "GPL570.gz": (
        source("GPL570.gz"),
        "d7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394",
    ),
    "GSE32072.gz": (
        source("GSE32072.gz"),
        "6cffd63b389ad9b58e091a5024ee32034868a34fb9ef821b9fad874e82ac8f26",
    ),
}


def data(folder, download):
    verify(folder, download, {**FILES, **EXTRA})
    with gzip.open(folder / "GPL10558.gz", "rt", encoding="latin1") as f:
        tel = {
            v[2]
            for line in f
            if len(v := line.split("\t")) >= 17 and "telomer" in v[16].lower()
        }
    coords = annotations(folder, "10558")[1]
    co, _ = read(folder, list(coords))
    genes = sorted(set.intersection(set(coords), *[set(x) for x, y in co.values()]))
    keep = [
        "train",
        "153470",
        "87411",
        "untreated",
        "59515",
        "59515_late",
        "20181",
        "20181_late",
        "55374",
        "55374_late",
    ]
    co = {k: co[k] for k in keep}
    rejected = {}
    for number, platform in [("32072", "96"), ("31161", "570")]:
        keys, symbols, raw = matrix(
            folder / f"GSE{number}.gz", number, annotations(folder, platform)[0]
        )
        for name, idx in pairs(keys):
            a, b = aggregate(symbols, raw, idx, genes)
            if number == "31161":
                valid = sorted(set(genes) & set(a) & set(b))
                pre, post = [
                    np.nan_to_num(np.stack([d[g] for g in valid])) for d in (a, b)
                ]

                # A blank visit can neither win nor define a correlation.
                def unit(z):
                    centered = z - z.mean(0)
                    norm = np.linalg.norm(centered, axis=0)
                    return centered / np.where(norm > 0, norm, np.nan)

                s = unit(pre).T @ unit(post)
                valid_score = np.isfinite(s)
                matches = int(
                    (
                        (
                            np.where(valid_score, s, -np.inf).argmax(1)
                            == np.arange(len(s))
                        )
                        & np.diag(valid_score)
                    ).sum()
                )
                print(name, "concordance", matches, len(s), flush=True)
                if matches / len(s) < 0.1:
                    rejected[name] = [matches, len(s)]
                    continue
            co[name] = a, b
    xx = []
    yy = []
    slices = {}
    offset = 0
    for name, (a, b) in co.items():
        n = len(next(iter(a.values())))
        missing = np.full(n, np.nan)
        x = np.array([a.get(g, missing) for g in genes]).T
        y = np.array([b.get(g, missing) for g in genes]).T
        y[~np.isfinite(x)] = np.nan
        xx.append(np.nan_to_num(x))
        yy.append(y)
        slices[name] = slice(offset, offset + n)
        offset += n
    return genes, coords, tel, np.vstack(xx), np.vstack(yy), slices, rejected


def first_stage(x, y, n):
    out = np.empty((*x.shape, 7))
    for test in np.array_split(np.random.default_rng(4701).permutation(n), 5):
        train = np.setdiff1d(np.arange(n), test)
        out[test] = shared_features(x[train], y[train], x[test])
    out[n:] = shared_features(x[:n], y[:n], x[n:])
    return out


def solve(a):
    return np.linalg.lstsq(a[:-1, :-1], a[:-1, -1], rcond=1.0e-12)[0]


def moments(z, y, w):
    v = np.concatenate([z, np.nan_to_num(y)[:, :, None]], axis=2)
    return np.transpose(v, (0, 2, 1)) @ (w[:, :, None] * v)


def errors(stats, coef):
    b = np.r_[coef, -1.0]
    return (stats @ b) @ b


def compare(a, b):
    return 100 * (1 - b.mean(-1) / a.mean(-1))


def summary(stats, dev, rng):
    # In dev the last column is the observed outcome. Drop just the two map inputs.
    short = np.r_[0:7, 9]
    base = np.r_[solve(dev.sum(0)[np.ix_(short, short)]), 0.0, 0.0]
    full = solve(dev.sum(0))
    eye = np.eye(len(full))
    mse = {
        k: float(errors(stats, b).mean())
        for k, b in zip(
            ["zero", "persistence", "own", "genome", "free", "refit", "mapped"],
            [eye[0] * 0, eye[1], eye[2], eye[3], eye[4], base, full],
            strict=True,
        )
    }
    a, b = errors(stats, base), errors(stats, full)
    idx = rng.integers(len(stats), size=(2000, len(stats)))
    boots = []
    for _ in range(500):
        d = dev[rng.integers(len(dev), size=len(dev))].sum(0)
        e = stats[rng.integers(len(stats), size=len(stats))]
        boots.append(
            compare(
                errors(e, np.r_[solve(d[np.ix_(short, short)]), 0.0, 0.0]),
                errors(e, solve(d)),
            )
        )
    return {
        "mse": mse,
        "gain": compare(a, b),
        "interval": bounds(compare(a[idx], b[idx])),
        "refit_interval": bounds(boots),
        "wins": int(sum(a > b)),
    }


def weights(y, subset):
    counts = np.isfinite(y).sum(0)
    valid = (counts >= 0.8 * len(y)) & subset
    w = np.isfinite(y) * valid
    if not valid.any():
        raise ValueError("no eligible outcomes")
    return w * (len(y) / np.maximum(1, counts)) / valid.sum(), int(valid.sum())


def matched(arm, target, other, truth, z, coeff, base):
    """Compare with same-size panels drawn without replacement, matching arms."""
    rng = np.random.default_rng(4705)
    residual = (z @ coeff - truth) ** 2
    ref = (z[:, :, :7] @ base - truth) ** 2
    keep = np.isfinite(truth).mean(0) >= 0.8
    target = target & keep
    eligible = other & keep

    def mean(v):
        return np.nansum(v, axis=0) / np.maximum(1, np.isfinite(v).sum(0))

    mse = mean(residual)
    control = mean(ref)
    draws = []
    for a in sorted(set(arm[target])):
        size = np.sum(target & (arm == a))
        pool = np.flatnonzero(eligible & (arm == a))
        if len(pool) < size:
            raise ValueError("insufficient matches")
        draws.append(pool[np.argsort(rng.random((999, len(pool))), axis=1)[:, :size]])
    j = np.hstack(draws)
    null = compare(control[j], mse[j])
    return {
        "as_good": int(np.sum(null >= compare(control[target], mse[target]))),
        "range": bounds(null),
        "median": float(np.median(null)),
    }


def run(folder, download):
    genes, coords, tel, x, y, slices, rejected = data(folder, download)
    n = slices.pop("train").stop
    p = len(genes)
    previous = set().union(*GROUPS.values())
    masks = {
        "all": np.array([g not in previous for g in genes]),
        "telomere": np.array([g in tel - previous for g in genes]),
        "other": np.array([g not in tel | previous for g in genes]),
        "five": np.isin(genes, GROUPS["primary"]),
    }
    print("prepared", x.shape, np.isnan(y[:n]).sum(), flush=True)
    features = first_stage(x, y, n)
    rng = np.random.default_rng(4703)
    same, near = neighborhood_matrix(genes, coords)
    arm = np.array([coords[g][0] for g in genes])
    ids = [np.flatnonzero(arm == a) for a in sorted(set(arm))]

    def signals(order):
        z = x[:, order].T.copy(order="C")
        m = np.zeros_like(z)
        for i in ids:
            if len(i) > 1:
                m[i] = (z[i].sum(0) - z[i]) / (len(i) - 1)
        h = np.stack((m, near @ z), axis=2)
        return h[np.argsort(order)].transpose(1, 0, 2)

    h = signals(np.arange(p))
    if not np.allclose(h[:, :, 0], (same @ x.T).T):
        raise ValueError("arm labels")
    z = np.concatenate([features, h], axis=2)
    w, _ = weights(y[:n], np.ones(p, dtype=bool))
    dev = moments(z[:n], y[:n], w)
    coeff = solve(dev.sum(0))
    ix = np.r_[0:7, 9]
    base = solve(dev.sum(0)[np.ix_(ix, ix)])
    reports = {}
    arrays = {}
    for name, s in slices.items():
        out = {}
        for panel, mask in masks.items():
            weights0, count = weights(y[s], mask)
            if panel in ("all", "telomere"):
                arrays[name, panel] = weights0
            out[panel] = {
                "p": count,
                **summary(moments(z[s], y[s], weights0), dev, rng),
            }
        out["telomere"]["matched"] = matched(
            arm, masks["telomere"], masks["other"], y[s], z[s], coeff, base
        )
        reports[name] = {"n": len(x[s]), "scores": out}
        print(
            name,
            [
                (k, round(v["gain"], 3), np.round(v["refit_interval"], 3).tolist())
                for k, v in out.items()
            ],
            flush=True,
        )
    # Refitted assignment controls. Reuse the common part of the training normal equations.
    common = np.dstack([features[:n], y[:n]]).reshape(-1, 8)
    fixed = common.T @ common
    nulls = {key: [] for key in arrays}
    for _ in range(99):
        h = signals(rng.permutation(p))
        hh = h[:n].reshape(-1, 2)
        cross = common.T @ hh
        gram = np.block([[fixed, cross], [cross.T, hh.T @ hh]])
        idx = np.r_[0:7, 8, 9, 7]
        b = solve(gram[np.ix_(idx, idx)])
        sq = (features @ b[:7] + h @ b[7:] - y) ** 2
        for key, w in arrays.items():
            nulls[key].append(np.nansum(sq[slices[key[0]]] * w) / len(w))
    for (name, panel), losses in nulls.items():
        report = reports[name]["scores"][panel]
        report["wrong_as_good"] = int(
            np.sum(np.array(losses) <= report["mse"]["mapped"] + 1e-12)
        )
    return rounded(
        {"n": n, "p": p, "coefficient": coeff, "rejected": rejected, "reports": reports}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    if digest(ROOT / "SHARED.md") != PLAN:
        raise ValueError("plan changed")
    output = json.dumps(run(a.folder, a.download), indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.write_text(output)
    elif (ROOT / "shared.json").read_text() != output:
        raise ValueError("result changed")
    else:
        print("Shared rule reproduced")


if __name__ == "__main__":
    main()
