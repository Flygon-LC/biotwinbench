"""Post-score sensitivity to tissue deletion. Separate solve and AUC implementation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import t

from .evaluate import tidy
from .lines import load, scale

HERE = Path(__file__).parent


def solve(a, b, y):
    x = np.column_stack((np.ones(len(a)), a))
    reg = np.full(x.shape[1], len(a) * 0.1)
    reg[0] = 0
    beta = np.zeros(len(reg))
    for _ in range(30):
        p = expit(x @ beta)
        grad = x.T @ (p - y) + reg * beta
        if np.max(np.abs(grad)) < 1e-9:
            return expit(beta[0] + b @ beta[1:])
        beta -= np.linalg.solve((x.T * (p * (1 - p))) @ x + np.diag(reg), grad)
    raise ValueError("Newton failed")


def auc(y, p):
    dif = p[y, None] - p[~y][None, :]
    return np.mean((dif > 0) + 0.5 * (dif == 0))


def audit(x, y, g):
    ps = np.empty((len(g), 2, 2))
    for site in np.unique(g):
        i = g == site
        a, b = scale(x[~i], x[i])
        for k in range(2):
            ps[i, k, 1] = solve(a, b, y[~i, k])
            ps[i, k, 0] = solve(
                np.delete(a, [x.shape[1] - 1, -1], 1),
                np.delete(b, [x.shape[1] - 1, -1], 1),
                y[~i, k],
            )
    err = ((ps - y[:, :, None]) ** 2).mean(axis=0)
    ranks = np.array([[auc(y[:, i], ps[:, i, j]) for j in range(2)] for i in range(2)])
    change = ranks[:, 1] - ranks[:, 0]
    return np.r_[
        100 * (1 - err[:, 1] / err[:, 0]), change, change[0] - change[1]
    ], ranks


def run(folder):
    a, b, c = load(folder, False)
    paired = np.isfinite(a[:, -2])
    x, y, g = a[paired, :-1], b[paired], c[paired]
    main, ranks = audit(x, y, g)
    if not np.allclose(
        main,
        json.loads((HERE / "lines.json").read_text())["exome"]["gains"],
        atol=2e-6,
        rtol=0,
    ):
        raise ValueError("different scores")
    omissions = {}
    for site in np.unique(g):
        i = g != site
        omissions[str(site)] = audit(x[i], y[i], g[i])[0].tolist()
    jack = np.array(list(omissions.values()))
    df = len(jack) - 1
    d = np.sqrt(df * np.mean((jack - jack.mean(0)) ** 2, axis=0)) * t.ppf(0.975, df)
    return tidy(
        {
            "auc": ranks.tolist(),
            "estimate": main.tolist(),
            "jackknife": np.column_stack((main - d, main + d)).tolist(),
            "omissions": omissions,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "line_audit.json"
    txt = json.dumps(run(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("refits differ")
        print("Matched tissue refits and separate solver.")
    else:
        path.write_text(txt)
