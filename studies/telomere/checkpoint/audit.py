"""Explicit refits, panel removal, forced interaction and calibration stress tests."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_proliferation import GRID, forecast, gram, press

from . import proliferation as pro
from .evaluate import ROOT, outside, residuals, rounded
from .sources import leukemia, lymphoma, verify


def ridge(x, y, t, link=False, curve=False):
    def center(a, b):
        sd = a.std(0)
        sd[sd < 1e-12] = 1
        return (a - a.mean(0)) / sd, (b - a.mean(0)) / sd

    def expand(z):
        cols = [z]
        if curve:
            cols.extend([z[:, [-2]] ** 2, z[:, [-1]] ** 2])
        if link:
            cols.append(z[:, [-2]] * z[:, [-1]])
        return np.hstack(cols)

    a, b = center(x, t)
    a, b = center(expand(a), expand(b))
    p = a.shape[1]
    target = np.r_[y - y.mean(), np.zeros(p)]
    fits = []
    for pen in (100, 10, 1, 0.1, 0.01):
        aug = np.vstack([a, np.sqrt(pen * len(y)) * np.eye(p)])
        fits.append(b @ np.linalg.lstsq(aug, target, rcond=None)[0] + y.mean())
    return np.stack(fits)


def direct(x, y, t, **kw):
    sq = []
    for i in range(len(y)):
        sq.append(
            (ridge(np.delete(x, i, 0), np.delete(y, i), x[[i]], **kw)[:, 0] - y[i]) ** 2
        )
    return ridge(x, y, t, **kw)[np.argmin(np.mean(sq, 0))]


def check_cases(d, other):
    growth = d[np.isfinite(d[:, 7])]
    for cohort, model, p in [
        (d, "baseline", 6),
        (d, "rna", 7),
        (growth, "add", 8),
        (growth, "link", 8),
        (growth, "curve", 8),
        (growth, "both", 8),
    ]:
        x = cohort[:, :p]
        y = cohort[:, -1]
        err = residuals(cohort, p == 8)[model]
        literal = [
            direct(
                np.delete(x, i, 0),
                np.delete(y, i),
                x[[i]],
                link=model in ("link", "both"),
                curve=model in ("curve", "both"),
            )[0]
            for i in range(len(y))
        ]
        np.testing.assert_allclose(literal, err + y, rtol=0, atol=1e-10)

    def z(a):
        r = rankdata(a, axis=0)
        return (r - r.mean(0)) / r.std(0)

    series = np.stack([z(other[:, 0]), z(other[:, 1])], 1)
    cases = np.stack(
        [
            np.column_stack([series[:, 0], m])
            for m in itertools.permutations(series[:, 1])
        ]
    )
    target = (d[:, -1] - d[:, 0].mean()) / d[:, 0].std()
    fit = direct(z(d[:, [0, 6]]), target, cases.reshape(-1, 2))
    pred = fit.reshape(len(cases), -1) * other[:, 0].std() + other[:, 0].mean()
    losses = np.mean((pred - other[:, -1]) ** 2, 1)
    result = outside(d, other)["adjusted"]
    np.testing.assert_allclose(losses[0], result["mse"], atol=1e-10)
    if np.sum(losses <= losses[0] + 1e-10) != result["as_good"]:
        raise ValueError("allocation count")


def group_mse(start, y, scores, counts, degree=2):
    """Case-weighted PRESS, deleting every repeated copy together."""
    base = np.log1p(start)
    target = np.log1p(y)
    cols = [np.ones_like(counts), np.broadcast_to(base, counts.shape)]
    if degree == 2:
        cols.append(np.broadcast_to(base**2, counts.shape))
    if scores is not None:
        cols.append(np.broadcast_to(scores, counts.shape))
    x = np.stack(cols, -1)
    xt = x.transpose(0, 2, 1) * counts[:, None, :]
    inv = np.linalg.solve(xt @ x, xt)
    diag = np.sum(x * inv.transpose(0, 2, 1), axis=2)
    residual = target - (x @ (inv @ target[..., None]))[..., 0]
    if np.max(diag) >= 1 - 1e-9:
        raise ValueError("singular deletion")
    return np.average((residual / (1 - diag)) ** 2, weights=counts, axis=1)


def check_kernel(k, y):
    values = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        ones = np.ones((len(y) - 1, 1))
        lhs = np.block(
            [[k[mask][:, mask] + np.eye(len(ones)), ones], [ones.T, np.zeros((1, 1))]]
        )
        sol = np.linalg.solve(lhs, np.r_[y[mask], 0.0])
        values.append(y[i] - k[i, mask] @ sol[:-1] - sol[-1])
    np.testing.assert_allclose(values, press(k, y), atol=1e-10, rtol=0)


def run(folder):
    genes, tel, x, y, rna, ihc, seen = pro.load(folder, False)
    n = len(y)

    def block(g):
        return gram(x, n, [genes.index(s) for s in g])

    k = 10 * gram(x, n, np.arange(len(genes)))
    check_kernel(k[:n], y)
    cycle = 0.1 * block(pro.CYCLE)
    excluded = set(tel + pro.COPY)
    rest = gram(x, n, [i for i, g in enumerate(genes) if g not in excluded])
    weight = min(GRID, key=lambda w: np.mean(press(w * rest[:n], y) ** 2))
    scores = {
        "all": forecast(k, y),
        "removed": forecast(rest * weight, y),
        "forced": forecast(k + 0.1 * block(tel) * block(pro.COPY), y),
    }
    rng = np.random.default_rng(4820)
    draws = rng.integers(n, size=(2000, n))

    def train(m):
        return np.vstack([forecast(m, y), [forecast(m, y, idx) for idx in draws]])

    full = train(k)
    panel = train(cycle)
    null = np.stack([forecast(k, rng.permutation(y)) for _ in range(499)])
    report = {
        "removed_weight": weight,
        "rna": {m: pro.mse(v[: len(rna)], rna) for m, v in scores.items()},
    }
    for name, mask in [("stain", seen), ("all_exact", np.ones_like(seen))]:
        j = np.flatnonzero(mask & np.isfinite(ihc).all(1))
        idx = j + len(rna)
        a, b = ihc[j].T
        counts = np.vstack(
            [
                np.ones(len(j)),
                rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=2000),
            ]
        )
        linear = group_mse(a, b, full[:, idx], counts, 1)
        np.testing.assert_allclose(
            linear[0], pro.calibrated(a, b, full[0, idx]), atol=1e-10
        )
        fit = group_mse(a, b, full[:, idx], counts)
        losses = {
            "linear": (group_mse(a, b, None, counts, 1), linear),
            "quadratic": (group_mse(a, b, None, counts), fit),
            "cycle": (group_mse(a, b, panel[:, idx], counts), fit),
        }
        gains = {m: pro.pct(c, v) for m, (c, v) in losses.items()}
        shuffled = group_mse(a, b, null[:, idx], np.ones((len(null), len(a))))
        report[name] = {
            "rank_loss": {m: pro.mse(v[idx], b) for m, v in scores.items()},
            "as_good": int(np.sum(shuffled <= fit[0])),
            "gain": {m: [v[0], *pro.interval(v[1:])] for m, v in gains.items()},
        }
    return rounded(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("expression", type=Path, nargs="?")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    verify(a.folder)
    d = leukemia(a.folder / "cll.docx")
    check_cases(d[np.isfinite(d[:, 6])], lymphoma(a.folder / "2363336.pdf"))
    s = json.dumps(run(a.expression or a.folder), indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.write_text(s)
    elif (ROOT / "audit.json").read_text() != s:
        raise ValueError("audit changed")
    print("Direct refits and calibration checks passed")
