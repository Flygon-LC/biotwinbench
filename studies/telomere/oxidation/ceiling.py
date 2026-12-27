"""Post-scoring upper limits for a single shared decreasing correction."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression

from biotwinbench.simulators import telomere_oxidation as m

from . import evaluate, sources

LOCK = "8e48840543127d596d6ec325abff7f37351cad3b219df68c61db70ca97f3f278"


def lines(indexes, c):
    o, g = indexes.T
    shared = c * np.maximum(o, 0) * np.maximum(g, 0)
    z = np.column_stack((g + shared, o + shared))
    if not np.isfinite(z).all() or abs(z).max() > 100:
        raise ValueError("Scores outside integer sweep limits")
    return np.rint(1_000_000 * z).astype(np.int64)


def orders(x):
    """Integer score at the mediant of each adjacent pair of exact crossings."""
    if x.dtype != np.int64 or x.min() < -100_000_000 or x.max() > 100_000_000:
        raise ValueError("Bad line encoding")
    a, b = x.T
    if len(set(zip(a, b, strict=True))) != len(x):
        raise ValueError("Collapse coincident score lines before the sweep")
    knots = {Fraction(0), Fraction(1)}
    for i in range(len(a)):
        l, r = a[i] - a[:i], b[i] - b[:i]
        for j in np.flatnonzero(l * r < 0):
            knots.add(Fraction(int(l[j]), int(l[j] - r[j])))
    for low, high in pairwise(sorted(knots)):
        n = low.numerator + high.numerator
        d = low.denominator + high.denominator
        v = a * (d - n) + b * n
        idx = np.argsort(v)
        if np.any(np.diff(v[idx]) <= 0):
            raise ArithmeticError("Score tie inside an open interval")
        yield idx


def curve(score, y):
    x, ix, count = np.unique(score, return_inverse=True, return_counts=True)
    z = np.bincount(ix, weights=y) / count
    f = isotonic_regression(z, weights=count.astype(float), increasing=False).x
    return x, f


def reduction(y, z):
    return 100 * (1 - np.sum((y - z) ** 2) / np.sum(y * y))


def upper(x, y):
    best = [-np.inf, -np.inf]
    n = 0
    for idx in orders(x):
        n += 1
        target = y[idx]
        for direction in (0, 1):
            z = isotonic_regression(target, increasing=bool(direction)).x
            best[direction] = max(best[direction], reduction(target, z))
    return n, best


def grid(x, y):
    scores = []
    for j in range(21):
        r = x[:, 0] * (20 - j) + x[:, 1] * j
        z, f = curve(r, y)
        scores.append(reduction(y, f[np.searchsorted(z, r)]))
    return scores


def corrected(p, c):
    fold = m.split(p.blocks, 51027, 5)
    baseline = np.empty(len(fold))
    estimate = np.empty(len(fold))
    index = np.empty((len(fold), 2))
    for k in range(5):
        test, train = np.where(fold == k)[0], np.where(fold != k)[0]
        baseline[test] = m.forecast(p, train, test, "base")[0][:, 0]
        index[test] = m.design(p, train, "two")[test, -2:]
        inner = m.split(p.blocks[train], 51028, 4)
        residual = np.empty(len(train))
        inside = np.empty((len(train), 2))
        for j in range(4):
            fit, valid = train[inner != j], train[inner == j]
            residual[inner == j] = (
                p.change[valid, 0] - m.forecast(p, fit, valid, "base")[0][:, 0]
            )
            inside[inner == j] = m.design(p, fit, "two")[valid, -2:]
        xp, fp = curve(lines(inside, c).sum(axis=1), residual)
        estimate[test] = np.interp(lines(index[test], c).sum(axis=1), xp, fp)
    return lines(index, c), p.change[:, 0] - baseline, estimate


def run(p):
    if sha256((sources.HERE / "CEILING.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Ceiling plan changed")
    out = {"plan": LOCK}
    for name, c in (("add", 0.0), ("interaction", 0.5)):
        x, y, pred = corrected(p, c)
        n, best = upper(x, y)
        rng = np.random.default_rng(51212)
        scrambled = [max(grid(x, rng.permutation(y))) for _ in range(99)]
        values = grid(x, y)
        shift = reduction(y, y.mean())
        if max(values) > best[0] + 1e-10:
            raise ArithmeticError("Grid exceeds bound")
        err = {"base": (y**2)[:, None], "curve": ((y - pred) ** 2)[:, None]}
        out[name] = {
            "orders": n,
            "best": best[0],
            "opposite": best[1],
            "grid": values,
            "intercept": shift,
            "centered": 100 * (best[0] - shift) / (100 - shift),
            "scrambled_grid": np.percentile(scrambled, [2.5, 50, 97.5]).tolist(),
            "held_out": evaluate.compare(
                evaluate.draws(p.blocks), err, "curve", "base"
            ),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    evaluate.save(
        run(sources.load(args.cache)[0]), sources.HERE / "ceiling.json", args.save
    )
