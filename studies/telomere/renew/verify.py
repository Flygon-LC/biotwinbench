"""Recalculate 656 calibration curve values using augmented least squares and pair differences."""

import numpy as np


def fit(x, y, p, a):
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    if p == 100:
        return np.repeat(y.mean(), len(a))
    aug = np.vstack([x / scale, np.eye(x.shape[1]) * np.sqrt(p * len(x))])
    mat = np.column_stack((aug, np.r_[np.ones(len(x)), np.zeros(x.shape[1])]))
    beta = np.linalg.lstsq(mat, np.r_[y, np.zeros(x.shape[1])], rcond=None)[0]
    return a / scale @ beta[:-1] + beta[-1]


def check(data, off):
    for i, (a, b) in enumerate(
        [("spain", "uk"), ("uk", "spain"), ("spain", "germany"), ("uk", "germany")]
    ):
        src, dst = data[a], data[b]
        y = src["y"]
        folds = np.random.default_rng(5720 + i).permutation(len(y)) % 5
        for name in ("raw", "rawSignal", "quadratic", "flag"):

            def matrix(d, name=name):
                x = d["x"][:, :3]
                if name == "rawSignal":
                    return np.c_[x, d["z"]]
                if name == "flag":
                    return np.c_[x, d["z"] > 0]
                if name == "quadratic":
                    return np.column_stack(
                        [x] + [x[:, j] * x[:, k] for j in range(3) for k in range(j, 3)]
                    )
                return x

            x = matrix(src)

            def score(p, x=x, y=y, folds=folds):
                costs = 0.0
                for k in range(5):
                    train = folds != k
                    costs += np.sum(
                        (fit(x[train], y[train], p, x[~train]) - y[~train]) ** 2
                    )
                return costs

            p = min([0.001, 0.01, 0.1, 1.0, 10.0, 100], key=score)
            err = fit(x, y, p, matrix(dst)) - dst["y"]
            # E over ordered test pairs of squared difference / 2 equals sample variance
            sq = (err[:, None] - err) ** 2
            u = sq.sum() / (len(err) * (len(err) - 1))
            out = [np.mean(err**2)] + [u / 2 + u / (2 * j) for j in range(1, 41)]
            np.testing.assert_allclose(
                out, off[a + "_" + b]["curve"][name], rtol=1e-10, atol=1e-10
            )
