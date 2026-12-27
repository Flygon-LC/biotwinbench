"""Does a chromosome arm provide useful information beyond whole-profile regression?"""

import argparse
import gzip
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_panels import arm_fit, expressed, genome_kernel
from studies.telomere.panels.evaluate import ROOT, gain
from studies.telomere.panels.pair import EXTERNAL, rescale
from studies.telomere.panels.sources import (
    FILES,
    digest,
    expr,
    mappings,
    series,
    verify,
)

PLAN = "6197bf76fd9d92a0f7de7cfccf64f880400c13b9b5f2e10b190f9f509a13a34a"
FILES_ARM = {
    **{k: FILES[k] for k in ["agilent", "affy", "GSE85047.gz"]},
    "gpl570.gz": EXTERNAL["gpl570.gz"],
    **{
        k + ".gz": (series(k), v)
        for k, v in {
            "GSE19804": "e96b0974243acd941824aeae9db13cbfc30663b45cbd9342bb14dad0d1372e91",
            "GSE19188": "5727861258fb9b30862ed41a2e72fda266641c92e4015e664ec79d3b80702915",
            "GSE17536": "803a797b0af96f14cb7d068ad902902f0ce75482afe84fb4839bd8297ad6f39f",
        }.items()
    },
}
TARGETS = ["ATRX", "FANCM", "ACD", "DAXX", "BLM", "BRCA1"]
PENALTIES = [0.01, 0.1, 1.0, 10.0]
GRID = [(l, w) for w in (0.0, 0.1, 1.0, 10.0) for l in PENALTIES]
LABELS = ["all", "arm", "sparse", "mix"]
PERMS = [
    v for v in itertools.permutations(range(6)) if all(i != j for i, j in enumerate(v))
]


def platform(folder):
    lookup = {}
    loc = defaultdict(set)
    with gzip.open(folder / "gpl570.gz", "rt", encoding="latin1") as f:
        for line in f:
            v = line.split("\t")
            if len(v) < 15 or not re.fullmatch("[A-Z0-9][A-Z0-9.-]*", v[2]):
                continue
            lookup[v[0]] = v[2]
            loc[v[2]].update(
                re.findall(r"(?<![A-Za-z0-9])(?:[1-9]|1[0-9]|2[0-2]|X|Y)[qp]", v[13])
            )
    return lookup, {k: next(iter(v)) for k, v in loc.items() if len(v) == 1}


def lungs(path, lookup, n, a, b):
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(f'!Sample_characteristics_ch1\t"{a.split(":")[0]}: '):
                tissue = np.array([s.strip('"') for s in line.strip().split("\t")[1:]])
                if set(tissue) != {a, b} or len(tissue) != n:
                    raise ValueError("unexpected tissue labels")
                return [expr(path, lookup, n, tissue == s) for s in [a, b]]
    raise ValueError("tissue missing")


def data(folder, download, *, panel_only=False):
    root = verify(folder, download, FILES_ARM)
    lookup, m = platform(root)
    train = expr(root / "GSE85047.gz", mappings(root)[1], 283)
    a, b = lungs(
        root / "GSE19188.gz", lookup, 156, "tissue type: tumor", "tissue type: healthy"
    )
    c, d = lungs(
        root / "GSE19804.gz",
        lookup,
        120,
        "tissue: lung cancer",
        "tissue: paired normal adjacent",
    )
    e = expr(root / "GSE17536.gz", lookup, 177)
    batches = {"lung91": a, "lung60": c, "colon177": e, "normal65": b, "normal60": d}
    genes = sorted(
        set.intersection(set(m), set(train), *(set(t) for t in batches.values()))
        - set(TARGETS)
    )
    if panel_only:
        return genes, train, m
    group = np.array([m[k] for k in genes])
    arms = [m[t] for t in TARGETS]
    if len(set(arms)) != 6 or len(genes) < 2000:
        raise ValueError("arm mapping")
    ix = [np.where(group == k)[0] for k in arms]
    x, y = [expressed(train, v) for v in [genes, TARGETS]]
    z, t = [
        np.vstack([expressed(batch, v) for batch in batches.values()])
        for v in [genes, TARGETS]
    ]
    sizes = [len(batch[TARGETS[0]]) for batch in batches.values()]
    if sizes != [91, 60, 177, 65, 60]:
        raise ValueError("cohort size")
    splits = dict(
        zip(batches, np.split(np.arange(len(z)), np.cumsum(sizes)[:-1]), strict=True)
    )
    return x, y, z, t, ix, arms, splits


def kernels(x, y, z, ix):
    base = genome_kernel(x, z)
    top = np.argsort(-abs(rescale(x).T @ rescale(y)), axis=0, kind="stable")[:20].T
    return base, [
        [genome_kernel(x[:, k], z[:, k]) for k in groups] for groups in (ix, top)
    ]


def cv(x, y, ix):
    grid = {k: GRID if k == "mix" else GRID[:4] for k in LABELS}
    errors = {k: np.zeros((len(g), 6)) for k, g in grid.items()}
    for v in np.array_split(np.random.default_rng(4650).permutation(len(y)), 5):
        u = np.setdiff1d(np.arange(len(y)), v)
        base, (local, sparse) = kernels(x[u], y[u], x[v], ix)
        for j in range(6):
            for name, kernel in zip(
                LABELS, [base, local[j], sparse[j], base], strict=True
            ):
                for r, (lam, w) in enumerate(grid[name]):
                    pred = arm_fit(kernel, local[j], y[u, j], lam, w)
                    errors[name][r, j] += ((pred - y[v, j]) ** 2).sum()
    return {name: [grid[name][i] for i in s.argmin(0)] for name, s in errors.items()}


def shuffled(base, local, y, t, settings):
    losses = []
    for j, (penalty, w) in enumerate(settings):
        row = [(t[:, j] - arm_fit(base, k, y[:, j], penalty, w)) ** 2 for k in local]
        losses.append(row)
    return np.array(losses)


def specificity(table, v):
    loss = table[:, :, v].mean(2)
    observed = np.trace(loss) / 6
    null = loss[np.arange(6), PERMS].mean(1)
    return {
        "actual": observed,
        "median_other": np.median(null),
        "ge": int((null <= observed + 1e-12).sum()),
        "pass": bool(observed < np.quantile(null, 0.05)),
    }


def resampled(base, local, y, t, settings, draw):
    # Collapse duplicate training rows by square-root multiplicity.
    u, count = np.unique(draw, return_counts=True)
    s = np.sqrt(count)

    def extract(q):
        return q[0][np.ix_(u, u)] * np.outer(s, s), q[1][:, u] * s

    full = extract(base)
    avg = y[draw].mean(0)
    centered = (y[u] - avg) * s[:, None]
    from scipy.linalg import solve

    def error(k):
        pred = []
        for j, (lam, w) in enumerate(settings[k]):
            a, b = extract(local[j])
            h = full[0] + w * a + lam * np.eye(len(u))
            pred.append(
                avg[j] + (full[1] + w * b) @ solve(h, centered[:, j], assume_a="pos")
            )
        return ((np.column_stack(pred) - t) ** 2).mean(1)

    a, b = error("mix"), error("all")
    return a, b


def training_refits(base, local, y, t, settings, splits, n=250):
    rng = np.random.default_rng(4651)
    results = {k: [] for k in splits}
    for _ in range(n):
        draw = rng.integers(len(y), size=len(y))
        a, b = resampled(base, local, y, t, settings, draw)
        for k, v in splits.items():
            idx = rng.choice(v, len(v))
            results[k].append(gain(a[idx].mean(), b[idx].mean()))
    return {k: np.quantile(r, [0.025, 0.975]).tolist() for k, r in results.items()}


def evaluate(root, download=False):
    if digest(ROOT / "ARM.md") != PLAN:
        raise ValueError("changed plan")
    x, y, z, t, ix, arms, splits = data(root, download)
    return compare(x, y, z, t, ix, arms, splits)


def compare(x, y, z, t, ix, arms, splits):
    settings = cv(x, y, ix)
    base, (local, sparse) = kernels(x, y, z, ix)
    loss = {}
    for name, blocks in zip(
        LABELS, [[base] * 6, local, sparse, [base] * 6], strict=True
    ):
        pred = np.column_stack(
            [
                arm_fit(blocks[j], local[j], y[:, j], *settings[name][j])
                for j in range(6)
            ]
        )
        loss[name] = (pred - t) ** 2
    tuned = shuffled(base, local, y, t, settings["mix"])
    fixed = shuffled(base, local, y, t, [(1.0, 1.0)] * 6)
    refits = training_refits(base, local, y, t, settings, splits)
    out = {
        "plan": PLAN,
        "targets": TARGETS,
        "arms": arms,
        "sizes": [len(k) for k in ix],
        "genes": x.shape[1],
        "tuning": settings,
        "perms": len(PERMS),
    }
    rng = np.random.default_rng(4652)
    for k, v in splits.items():
        idx = rng.choice(v, (2000, len(v)))
        report = {
            "n": len(v),
            "mse": {s: l[v].mean(0).tolist() for s, l in loss.items()},
            "tuned": specificity(tuned, v),
            "fixed": specificity(fixed, v),
            "refits": refits[k],
        }
        for s in LABELS[:3]:
            a, b = loss["mix"], loss[s]
            report[s] = {
                "gain": gain(a[v].mean(), b[v].mean()),
                "selected": gain(a[v, :2].mean(), b[v, :2].mean()),
                "remaining": gain(a[v, 2:].mean(), b[v, 2:].mean()),
                "range": np.quantile(
                    gain(a[idx].mean((1, 2)), b[idx].mean((1, 2))), [0.025, 0.975]
                ).tolist(),
            }
        report["pass"] = bool(
            min(report[s]["gain"] for s in LABELS[:3]) > 0
            and min(report["all"]["range"][0], refits[k][0], report["all"]["remaining"])
            > 0
            and report["tuned"]["pass"]
            and report["fixed"]["pass"]
        )
        out[k] = report
    out["pass"] = all(out[k]["pass"] for k in list(splits)[:3])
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
    elif r != json.loads((ROOT / "arm.json").read_text()):
        raise SystemExit("arm mismatch")
    else:
        print("Chromosome tests reproduced.")
