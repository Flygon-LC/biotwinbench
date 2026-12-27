"""Family-level cross-specimen predictions with independent source and target refits."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from .evaluate import ROOT, SEED
from .sources import paired

MODELS = ["within", "same", "other", "both", "quadratic", "imported", "opposite"]
MAP = [2, 3, 0, 1]
ALT = [3, 2, 1, 0]


def transform(x, train):
    v = np.sort(x[train], axis=0)
    n = len(train)
    pos = np.array(
        [
            a.searchsorted(b, "left") + a.searchsorted(b, "right")
            for a, b in zip(v.T, x.T, strict=True)
        ]
    ).T
    return ndtri(np.clip(pos, 1, 2 * n - 1) / (2 * n))


def trend(age):
    a = (age - 45) / 10
    return np.c_[np.ones(len(age)), a, a * a]


def learn(age, x):
    z = ndtri((rankdata(x, axis=0) - 0.5) / len(age))
    a = trend(age)
    e = z - a @ np.linalg.lstsq(a, z, rcond=None)[0]
    return np.array([(e * e[:, order]).sum() / (e * e).sum() for order in (MAP, ALT)])


def residual(z, x, train):
    # Batched over four channels, rows always correspond to complete families.
    t = x[:, train, :]
    left = t.transpose(0, 2, 1)
    b = np.linalg.solve(left @ t, left @ z[:, train, :])
    return z - x @ b


def errors(age, x, indices, folds, coefs):
    result = np.zeros((len(indices), len(MODELS), 4))
    for fold in range(5):
        valid = folds[indices] == fold
        train = indices[~valid]
        norm = transform(x, train)
        z = np.broadcast_to(norm.T[:, :, None], (4, len(age), 1))
        a = np.broadcast_to(trend(age), (4, len(age), 3))
        within = np.concatenate((a, z[[1, 0, 3, 2]]), axis=2)
        same = z[MAP]
        other = z[ALT]
        both = np.concatenate((within, same, other), axis=2)
        # Coefficients for each direction are learned from training rows alone.
        g = both[:, :, 3:]
        quad = np.concatenate([both, g * g, g * np.roll(g, 1, axis=2)], axis=2)
        w = residual(np.concatenate([z, same, other], axis=2), within, train)
        base = w[:, :, 0]
        pp = [
            base,
            *[
                residual(z, design, train)[:, :, 0]
                for design in (
                    np.concatenate((within, same), axis=2),
                    np.concatenate((within, other), axis=2),
                    both,
                    quad,
                )
            ],
            base - coefs[0] * w[:, :, 1],
            base - coefs[1] * w[:, :, 2],
        ]
        result[valid] = np.array(pp).transpose(2, 0, 1)[indices[valid]] ** 2
    return result


def folds(n, seed):
    return np.random.default_rng(seed).permutation(n) % 5


def run(folder, reps=1200):
    rng = np.random.default_rng(SEED)
    data = {key: paired(folder, key) for key in ("cn", "de")}
    out = {}
    for source, target in [("cn", "de"), ("de", "cn")]:
        a, x = data[target]
        s, m = data[source]
        coeff = learn(s, m)

        def score(ix, b, seed, a=a, x=x):
            return errors(a, x, ix, folds(len(a), seed), b)

        losses = np.mean(
            [score(np.arange(len(a)), coeff, SEED + j) for j in range(10)], axis=0
        )
        boot = []
        for j in range(reps):
            sub = rng.integers(len(s), size=len(s))
            idx = rng.integers(len(a), size=len(a))
            boot.append(score(idx, learn(s[sub], m[sub]), SEED + 100 + j).mean((0, 2)))
        avg = losses.mean((0, 2))
        samples = np.array(boot).T

        def comp(i, k, avg=avg, samples=samples):
            return [
                float(100 * (1 - avg[i] / avg[k])),
                *map(
                    float,
                    np.quantile(100 * (1 - samples[i] / samples[k]), [0.025, 0.975]),
                ),
            ]

        out[target] = {
            "n": len(a),
            "imported_slopes": coeff.tolist(),
            "loss_by_direction": dict(
                zip(MODELS, losses.mean(0).tolist(), strict=True)
            ),
            "vs_within": {k: comp(j, 0) for j, k in enumerate(MODELS) if j},
            "matching_vs_other": comp(1, 2),
            "imported_vs": {k: comp(5, j) for j, k in enumerate(MODELS) if j != 5},
        }
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda s: round(float(s), 7)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run(args.folder)
    path = ROOT / "pairs.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError("Cross-specimen mismatch")
        print("Cross-specimen comparisons reproduced")
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
