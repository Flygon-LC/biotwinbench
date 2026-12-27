"""Optional SciPy cross-check. Shares the verified column extraction only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .sources import load


def design(batch, years, first, linked):
    x = batch[:, :7]
    q = (rankdata(batch[:, 7]) - 0.5) / len(batch)
    if linked:
        x = np.c_[x, q, q**2]
    if not years:
        return x, batch[:, 8]
    if linked:
        x = np.c_[x, batch[:, 8]]
    time, indicator = batch[:, 14:16].T if first else batch[:, 12:14].T
    cutoff = 365.25 * years
    seen = (time >= cutoff) | (indicator == 1)
    return x[seen], ((indicator == 1) & (time <= cutoff))[seen].astype(float)


def check(folder):
    archive = json.loads(Path(__file__).with_name("results.json").read_text())
    batches = load(folder)
    count = 0
    for outcome in ("assay0", "death5", "first5", "death3", "first3"):
        for key, data in (("main", batches), ("reverse", batches[::-1])):
            for fit in ("base", "linked"):
                (x, y), (z, u) = [
                    design(
                        batch,
                        int(outcome[-1]),
                        outcome.startswith("first"),
                        fit == "linked",
                    )
                    for batch in data
                ]
                avg = x.mean(axis=0)
                scale = x.std(axis=0)
                scale[scale == 0] = 1
                X = np.c_[np.ones(len(y)), (x - avg) / scale]

                def loss(b, X=X, y=y):
                    s = X @ b
                    reg = np.r_[0.0, b[1:] * 0.05]
                    return (np.logaddexp(0.0, s) - s * y).mean() + b @ reg / 2, X.T @ (
                        expit(s) - y
                    ) / len(y) + reg

                sol = minimize(
                    loss,
                    np.zeros(X.shape[1]),
                    jac=True,
                    method="BFGS",
                    options={"gtol": 1.0e-10},
                )
                if np.linalg.norm(sol.jac) > 1.0e-7:
                    raise ValueError("Fit did not converge")
                p = expit((z - avg) / scale @ sol.x[1:] + sol.x[0])
                n = u.sum()
                auc = (rankdata(p.round(10)) @ u - n * (n + 1) / 2) / (n * (len(u) - n))
                scores = archive[outcome][key]["scores"][fit]
                np.testing.assert_allclose(
                    [np.mean((p - u) ** 2), auc, np.mean(u - p)],
                    [scores["brier"], scores["auc"], scores["gap"]],
                    atol=1e-7,
                    rtol=0,
                )
                count += 1
    print(f"Independent fits verified {count} combinations across both directions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
