"""Transfer tests on simultaneous molecular readouts. No follow-up data are used."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist

from biotwinbench.simulators.telomere_panels import (
    PANEL,
    designs,
    expressed,
    masked_system,
)
from studies.telomere.panels.evaluate import (
    ROOT,
    gain,
    matched_panels,
    shuffled,
    strata,
)
from studies.telomere.panels.sources import digest, load

PLAN = "721585429107a37ed31a828b209aed75491d6d48d8896d2fbb552fbeffeccdd9"


def mse(v, p):
    return ((v - p) ** 2).mean(0)


def solve(a, y, b, kernel=False):
    x = (a - a.mean(0)) / a.std(0).clip(1e-10)
    z = (b - a.mean(0)) / a.std(0).clip(1e-10)
    if kernel:
        med = np.median(pdist(x, "sqeuclidean"))
        f = np.exp(-cdist(x, x, "sqeuclidean") / med)
        coeff = np.linalg.solve(f + len(x) * 0.01 * np.eye(len(x)), y - y.mean(0))
        return y.mean(0) + np.exp(-cdist(z, x, "sqeuclidean") / med) @ coeff
    return y.mean(0) + z @ np.linalg.solve(
        x.T @ x + 0.1 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean(0))
    )


def comparison(a, y, b, t, lam=0.1):
    seed = np.column_stack([b, t])
    return np.array([mse(t, seed @ w + c) for c, w in masked_system(a, y, lam)])


def statistics(a, y, b, t):
    own, full = comparison(a, y, b, t)
    _, six = comparison(a[:, :0], y, b[:, :0], t)
    kernel = []
    for j in range(7):
        ix = [k for k in range(7) if (j < 4) == (k < 4) and k != j]
        kernel.append(
            solve(
                np.column_stack([a, y[:, ix]]),
                y[:, j],
                np.column_stack([b, t[:, ix]]),
                True,
            )
        )
    models = {
        "own": own,
        "full": full,
        "six": six,
        "kernel": mse(t, np.column_stack(kernel)),
        "base": mse(t, solve(a, y, b)),
    }
    return {
        name: {
            "mse": v.tolist(),
            "overall": v.mean(),
            "full_vs_this": gain(full.mean(), v.mean()),
        }
        for name, v in models.items()
    }


def shuffled_loss(a, y, b, t, groups):
    rng = np.random.default_rng(4631)
    _, (c, w) = masked_system(a, y)
    pred = np.column_stack([b, t]) @ w + c
    # Isolate only the contributions of the opposite block, keeping own inputs real.
    opposite = w[-7:].copy()
    opposite[:4, :4] = 0
    opposite[4:, 4:] = 0
    contribution = np.array([t, t - solve(a, y, b)]) @ opposite
    loss = np.mean((t - pred) ** 2)
    errors = []
    for _ in range(999):
        ix = shuffled(groups, rng)
        errors.append(
            ((t - pred + contribution - contribution[:, ix]) ** 2).mean((1, 2))
        )
    return [float((1 + np.sum(e <= loss + 1e-12)) / 1000) for e in np.array(errors).T]


def run(x, r, z, s, keys, full_check=True):
    i, j = [np.isfinite(p[:, :3]).all(1) for p in [x, z]]
    a, b = [designs(p, g)["expanded"][k] for p, g, k in [(x, r, i), (z, s, j)]]
    y, t = [expressed(g, PANEL)[k] for g, k in [(r, i), (s, j)]]
    m = statistics(a, y, b, t)
    own, full = comparison(a, y, b, t)
    out = {
        "n": [len(y), len(t)],
        "scores": m,
        "genes": dict(zip(PANEL, gain(full, own).tolist(), strict=True)),
        "blocks": [
            gain(full[u].mean(), own[u].mean()) for u in [slice(4), slice(4, None)]
        ],
    }
    for lam in [0.01, 1]:
        g, h = comparison(a, y, b, t, lam)
        out[str(lam)] = gain(h.mean(), g.mean())
    if not full_check:
        return out
    out["shuffles"] = shuffled_loss(a, y, b, t, strata(z[j], True))
    rng = np.random.default_rng(4630)
    boot = []
    for _ in range(2000):
        u = rng.integers(len(y), size=len(y))
        v = rng.integers(len(t), size=len(t))
        g, h = comparison(a[u], y[u], b[v], t[v])
        boot.append(np.r_[gain(h.mean(), g.mean()), gain(h, g)])
    out["bootstrap"] = np.quantile(boot, [0.025, 0.975], axis=0).T.tolist()
    gains = []
    for genes in matched_panels(r, keys, i):
        g, h = comparison(a, expressed(r, genes)[i], b, expressed(s, genes)[j])
        gains.append(gain(h.mean(), g.mean()))
    out["matched"] = {
        "median": float(np.median(gains)),
        "p95": float(np.quantile(gains, 0.95)),
        "at_least": int(np.sum(np.array(gains) >= m["own"]["full_vs_this"])),
    }
    out["pass"] = bool(
        all(v["full_vs_this"] > 0 for k, v in m.items() if k != "full")
        and min(out["blocks"]) > 0
        and out["bootstrap"][0][0] > 0
        and out["matched"]["p95"] < m["own"]["full_vs_this"]
        and max(out["shuffles"]) < 0.05
    )
    return out


def evaluate(folder):
    if digest(ROOT / "MASK.md") != PLAN:
        raise ValueError("different design")
    x, z, r, a, b = load(folder)
    keys = r.keys() & a.keys() & b.keys()
    out = {"plan": PLAN, "genes": PANEL}
    for name, src, c, dst, d in [
        ("rna_to_nrc", x, r, z, b),
        ("nrc_to_rna", z, b, x, r),
        ("array_to_nrc", x, a, z, b),
        ("nrc_to_array", z, b, x, a),
    ]:
        out[name] = run(src, c, dst, d, keys, "rna" in name)
    out["pass"] = bool(
        out["rna_to_nrc"]["pass"]
        and out["nrc_to_rna"]["pass"]
        and all(
            out[k]["scores"]["own"]["full_vs_this"] > 0
            for k in ["array_to_nrc", "nrc_to_array"]
        )
    )
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: float(f"{float(x):.8g}")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--print", action="store_true")
    args = p.parse_args()
    r = evaluate(args.folder)
    if args.print:
        print(json.dumps(r, indent=2))
    elif r != json.loads((ROOT / "mask.json").read_text()):
        raise SystemExit("mask mismatch")
    else:
        print("Hidden-gene predictions and specificity tests reproduced.")
