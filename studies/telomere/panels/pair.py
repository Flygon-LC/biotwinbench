"""External evaluation of a selected pair. No outcome or event time in any fit."""

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_panels import (
    DIRECT,
    EXTRA,
    GROWTH,
    PANEL,
    expressed,
)
from studies.telomere.panels.evaluate import ROOT, gain
from studies.telomere.panels.sources import digest, expr, load, mappings, series, verify

PLAN = "f6eb352c30857c65840b744509e0544b51d7bd07ecfe73a1b3ce2496c3c4ea99"
EXTERNAL = {
    "gpl570.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz",
        "d7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394",
    ),
    "GSE73517.gz": (
        series("GSE73517"),
        "e9919701137540c4ee6aa45d60688f89e517216c3b25d498291d638836915bfa",
    ),
    "GSE16476.gz": (
        series("GSE16476"),
        "c06152290cb103f4bfe93a1bd1514bf40788e30b284a08d56f9410912e03c2b0",
    ),
    "GSE42568.gz": (
        series("GSE42568"),
        "43b93f72f1d81838dcd2a5b6ccc3bc1875e46230dad0d7346236773a99e32b76",
    ),
    "GSE53757.gz": (
        series("GSE53757"),
        "01f518c02a017851e2e071351284ca932c974b4926cb36611841a03c038dcedf",
    ),
}
TARGETS = ["ATRX", "FANCM"]
ORDINARY = [k for k in GROWTH + EXTRA + PANEL if k not in ["DKC1", "CD68", *TARGETS]]


def tissue(path, name, count):
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith('!Sample_characteristics_ch1\t"tissue: '):
                select = np.array(
                    [
                        s.strip('"') == "tissue: " + name
                        for s in line.strip().split("\t")[1:]
                    ]
                )
                if select.sum() != count:
                    raise ValueError("tissue size")
                return select
    raise ValueError("missing labels")


def external(root, download=False):
    p = verify(root, download, EXTERNAL)
    ag = mappings(p)[0]
    anno = {}
    with gzip.open(p / "gpl570.gz", "rt", encoding="latin1") as f:
        for line in f:
            cols = line.split("\t")
            if len(cols) > 2 and re.fullmatch("[A-Z0-9][A-Z0-9.-]*", cols[2]):
                anno[cols[0]] = cols[2]
    breast = p / "GSE42568.gz"
    kidney = p / "GSE53757.gz"
    return {
        "NB88": expr(p / "GSE16476.gz", anno, 88),
        "NB105": expr(p / "GSE73517.gz", ag, 105),
        "breast": expr(breast, anno, 121, tissue(breast, "breast cancer", 104)),
        "renal": expr(
            kidney, anno, 144, tissue(kidney, "clear cell renal cell carcinoma", 72)
        ),
        "normal": expr(kidney, anno, 144, tissue(kidney, "normal kidney", 72)),
    }


def rescale(u):
    v = u - u.mean(0)
    return v / np.maximum(np.linalg.norm(v, axis=0), 1e-12)


def ridge(x, y, b, lam=0.1):
    xm = x.mean(0)
    ym = y.mean(0)
    sd = x.std(0).clip(1e-12)
    z = (x - xm) / sd
    beta = (
        np.linalg.solve(z.T @ z + lam * len(x) * np.eye(z.shape[1]), z.T @ (y - ym))
        / sd[:, None]
    )
    return (b - xm) @ beta + ym, beta


def select(a, genes):
    pre = expressed(a, ORDINARY)
    y = expressed(a, TARGETS)
    u = expressed(a, genes)
    e = rescale(y - ridge(pre, y, pre)[0])
    raw = rescale(u - ridge(pre, u, pre)[0])
    delta = abs(raw.T @ e)
    growth = rescale(expressed(a, GROWTH).mean(1))
    diff = abs((growth @ rescale(u))[:, None] - (growth @ rescale(y))[::-1])
    return [
        [genes[i] for i in ix]
        for ix in np.argsort(-delta, axis=0, kind="stable")[:10].T
    ], [
        [genes[i] for i in ix] for ix in np.argsort(diff, axis=0, kind="stable")[:499].T
    ]


def mse(y, p):
    return ((y - p) ** 2).mean(0)


def joint(x, y, b, t, lam=0.1):
    # Use a single standardized cross-product matrix per model and leave one target out.
    train = np.column_stack([x, y])
    test = np.column_stack([b, t])
    pred = np.empty_like(t)
    for j in (0, 1):
        keep = np.arange(train.shape[1]) != train.shape[1] - 2 + j
        pred[:, j] = ridge(train[:, keep], y[:, j : j + 1], test[:, keep], lam)[0][:, 0]
    return pred


def compare(x, y, b, t, lam=0.1):
    e = mse(t, ridge(x, y, b, lam)[0])
    l = mse(t, joint(x, y, b, t, lam))
    return np.r_[gain(l.mean(), e.mean()), gain(l, e)]


def stronger(A, y, B, t):
    pred = np.column_stack(
        [
            ridge(x, y[:, j : j + 1], b)[0]
            for j, (x, b) in enumerate(zip(A, B, strict=True))
        ]
    )
    both = np.column_stack(
        [
            ridge(np.c_[x, y[:, 1 - j]], y[:, j : j + 1], np.c_[b, t[:, 1 - j]])[0]
            for j, (x, b) in enumerate(zip(A, B, strict=True))
        ]
    )
    e = mse(t, pred)
    l = mse(t, both)
    return np.r_[gain(l.mean(), e.mean()), gain(l, e)], e, l


def alternatives(a, z, x, y, b, t, names):
    losses = []
    base = mse(t, ridge(x, y, b)[0])
    for j in range(2):
        loss = []
        for k in names[j]:
            p, _ = ridge(np.c_[x, a[k]], y[:, j : j + 1], np.c_[b, z[k]])
            loss.append(mse(t[:, j : j + 1], p)[0])
        losses.append(gain(np.array(loss), base[j]))
    return np.array(losses)


def run(a, z, choices, primary):
    x, y = [expressed(a, v) for v in (ORDINARY, TARGETS)]
    b, t = [expressed(z, v) for v in (ORDINARY, TARGETS)]
    selected, names = choices
    A = [np.c_[x, expressed(a, k)] for k in selected]
    B = [np.c_[b, expressed(z, k)] for k in selected]
    point = compare(x, y, b, t)
    stronger_gain, e, l = stronger(A, y, B, t)
    out = {
        "n": len(t),
        "ordinary": point.tolist(),
        "stronger": stronger_gain.tolist(),
        "ref": mse(t, ridge(x, y, b)[0]).tolist(),
        "linked": mse(t, joint(x, y, b, t)).tolist(),
        "broad": e.tolist(),
        "broad_linked": l.tolist(),
        "alone": mse(t, joint(x[:, :0], y, b[:, :0], t)).tolist(),
        "low": compare(x, y, b, t, 0.01).tolist(),
        "high": compare(x, y, b, t, 1.0).tolist(),
    }
    if not primary:
        return out
    frozen = ridge(x, y, b)[0]
    err = mse(t, joint(x, y, b, t)).mean()
    leftover = t - frozen
    rng = np.random.default_rng(4633)
    # Each pair has its own partner coefficient. No target's value is supplied to its own fit.
    co = np.array(
        [
            ridge(np.c_[x, y[:, 1 - j]], y[:, j : j + 1], np.c_[b, t[:, 1 - j]])[1][
                -1, 0
            ]
            for j in [0, 1]
        ]
    )
    actual = joint(x, y, b, t)
    shuffled = [
        mse(
            t, actual + (leftover[rng.permutation(len(t))] - leftover)[:, ::-1] * co
        ).mean()
        for _ in range(999)
    ]
    out["shuffle_p"] = (1 + int(np.sum(np.array(shuffled) <= err + 1e-12))) / 1000
    gains = alternatives(a, z, x, y, b, t, names)
    out["other_p95"] = np.quantile(gains, 0.95, axis=1).tolist()
    out["other_ge"] = (gains >= point[1:, None]).sum(1).tolist()
    rng = np.random.default_rng(4632)
    dist = []
    for _ in range(2000):
        u = rng.integers(len(x), size=len(x))
        v = rng.integers(len(t), size=len(t))
        g = compare(x[u], y[u], b[v], t[v])
        h = stronger([d[u] for d in A], y[u], [d[v] for d in B], t[v])[0]
        dist.append(np.r_[g, h])
    ci = np.quantile(dist, [0.025, 0.975], axis=0).T
    out["intervals"] = ci.tolist()
    out["pass"] = bool(
        min(point) > 0
        and min(stronger_gain) > 0
        and min(ci[0, 0], ci[3, 0]) > 0
        and out["shuffle_p"] < 0.05
        and np.all(point[1:] > out["other_p95"])
    )
    return out


def evaluate(root, download=False):
    if digest(ROOT / "PAIR.md") != PLAN:
        raise ValueError("plan changed")
    _, _, r, a, b = load(root, download)
    d = external(root, download)
    genes = sorted(
        set.intersection(*(set(v) for v in [r, a, b, *d.values()]))
        - set(GROWTH + EXTRA + DIRECT + PANEL)
    )
    result = {"plan": PLAN, "candidates": len(genes), "controls": ORDINARY}
    for name, train in [("NRC", b), ("RNA", r), ("Agilent", a)]:
        choices = select(train, genes)
        result[name] = {
            "selected": choices[0],
            **{k: run(train, v, choices, name == "NRC") for k, v in d.items()},
        }
    result["pass"] = all(result["NRC"][k]["pass"] for k in ("NB88", "NB105"))
    return json.loads(
        json.dumps(result, allow_nan=False),
        parse_float=lambda x: float(f"{float(x):.8g}"),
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
    elif r != json.loads((ROOT / "pair.json").read_text()):
        raise SystemExit("pair mismatch")
    else:
        print("Outside tests of paired RNA measurements reproduced.")
