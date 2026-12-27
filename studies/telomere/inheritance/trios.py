"""Assess scale-adapted Dutch slopes on the complete-age GA4K family table."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .evaluate import HERE, clean
from .sources import FILES, sheet, verify

PLAN = "cff24b0f43645df74418547ce2f5e1f8350c1a1f9c3dee00390a933ae94472bb"
ROBUST = "3767678496f972de77e70a85a7b2eac55d854587b0bace9f4121c992d71ee9c2"
INPUTS = {
    "trio-source.zip": FILES["trio-source.zip"],
    "dutch-slopes.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC6904582.1/41598_2019_55109_MOESM3_ESM.xlsx",
        "86b57ae2e03fae69470bd2a087cd06d66a11dc0405643e9e7f2a901cec06600e",
    ),
}


def load(directory, download=False):
    root = verify(directory, download, INPUTS)
    rows = sheet(root / "dutch-slopes.xlsx", "regression.stats")
    if rows[27][0].strip() != "MTL ~ Age" or rows[27][2] != "*** -0.34":
        raise ValueError("Child-age regression changed")
    beta = np.array(
        [
            [float(str(x).split()[-1]) if x != "-" else 0 for x in rows[j][2:7]]
            for j in [7, 17]
        ]
    )
    if not np.array_equal(
        beta, [[-0.13, 0.42, 0.25, 0.25, -0.08], [-0.17, 0.41, 0.24, 0, 0]]
    ):
        raise ValueError("Dutch slopes changed")
    with ZipFile(root / "trio-source.zip") as f:
        book = f.read("fig2_source_data.xlsx")
    records = sheet(io.BytesIO(book), "fig2abc")
    if len({r[0] for r in records[1:]}) != 75 or records[0][2:] != (
        "child_age",
        "child_mean_tl",
        "mother_age",
        "mother_mean_tl",
        "father_age",
        "father_mean_tl",
        "note",
    ):
        raise ValueError("Trio schema")
    aged = []
    all_rows = []
    flag = []
    for _, _, age, y, ma, m, fa, f, note in records[1:]:
        all_rows.append([y, m, f])
        if all(isinstance(a, int) for a in (age, ma, fa)):
            aged.append([y, age, m, f, ma - age, fa - age])
            flag.append(note == "excluded for regression")
    technical = sheet(io.BytesIO(book), "fig2de")
    if technical[0] != (
        "child_mean_tl",
        "mother_mean_tl",
        "father_mean_tl",
        "child_age",
        "father_age_at_birth",
        "mother_age_at_birth",
        "child_mean_read_length",
    ):
        raise ValueError("Technical schema")
    tech = [
        [y, a, m, f, ma, fa, length] for y, m, f, a, fa, ma, length in technical[1:]
    ]
    if (len(aged), sum(flag), len(tech), len(all_rows)) != (71, 3, 68, 75):
        raise ValueError("Unexpected counts")
    return (
        beta,
        np.array(aged, float),
        np.array(flag),
        np.array(tech, float),
        np.array(all_rows, float),
    )


def predictions(rows, beta, counts, stress=False):
    """One result per resample and label. No copy of that label in the fit."""
    n = len(rows)
    w = counts[:, None, :] * (1.0 - np.eye(n))[None, :, :]
    w = w.reshape(-1, n)
    w /= w.sum(axis=1, keepdims=True)
    ix = np.tile(np.arange(n), len(counts))

    def standardize(X):
        center = w @ X
        sd = np.sqrt(np.maximum(w @ (X * X) - center**2, 0))
        sd[sd == 0] = 1.0
        return (X[None, :, :] - center[:, None, :]) / sd[:, None, :], center, sd

    z, mu, sd = standardize(rows)
    x = z[:, :, 1:]
    y = z[:, :, 0]
    out = {"mean": mu[:, 0]}
    idx = np.arange(len(ix))

    def back(v):
        return mu[:, 0] + sd[:, 0] * v

    noage = rows.shape[1] == 3
    predictors = x[idx, ix]
    regular = beta[0]
    reverse = regular[[0, 2, 1, 4, 3]]
    if noage:
        regular = regular[1:3]
        reverse = reverse[1:3]
    else:
        out["reduced"] = back(predictors[:, :5] @ beta[1])
    for key, slopes in [
        ("dutch", regular),
        ("swapped", reverse),
        ("symmetric", (regular + reverse) / 2),
    ]:
        out[key] = back(predictors[:, : len(slopes)] @ slopes)
    age = [] if noage else [0, 3, 4] + ([5] if rows.shape[1] == 7 else [])
    mother = 0 if noage else 1
    father = mother + 1

    def fit(name, X, penalty=0):
        # Columns have weighted mean zero. The intercept enters on back-transform.
        xt = X.transpose(0, 2, 1) * w[:, None, :]
        gram = xt @ X + penalty * np.eye(X.shape[2])
        cross = xt @ y[:, :, None]
        coef = (
            np.linalg.solve(gram, cross)
            if penalty
            else np.linalg.pinv(gram, hermitian=True) @ cross
        )
        out[name] = back((X[idx, ix] * coef[:, :, 0]).sum(axis=1))

    if age:
        fit("age", x[:, :, age])
    fit("mother", x[:, :, age + [mother]])
    fit("father", x[:, :, age + [father]])
    mid = rows[:, [1 + mother, 1 + father]].mean(axis=1, keepdims=True)
    fit("average", np.concatenate([x[:, :, age], standardize(mid)[0]], axis=2))
    fit("both", x)
    fit("ridge", x, 0.1)
    if stress:
        out["age_terms"] = back(predictors[:, age] @ regular[age])
        out["child_only"] = back(-0.34 * predictors[:, 0])
        fit("age_ridge", x[:, :, age], 0.1)
        fit(
            "mean_z",
            np.concatenate(
                [x[:, :, age], x[:, :, 1:3].mean(axis=2, keepdims=True)], axis=2
            ),
        )
    i, j = np.triu_indices(x.shape[2])
    quad = x[:, :, i] * x[:, :, j]
    quad -= np.sum(w[:, :, None] * quad, axis=1, keepdims=True)
    scales = np.sqrt(np.sum(w[:, :, None] * quad**2, axis=1, keepdims=True))
    quad /= np.where(scales > 1e-12, scales, 1.0)
    fit("quadratic", np.concatenate([x, quad], axis=2), 0.1)
    if stress:
        keep = np.isin(i, age) & np.isin(j, age)
        fit("age_quad", np.concatenate([x[:, :, age], quad[:, :, keep]], axis=2), 0.1)
    return {k: v.reshape(-1, n) for k, v in out.items()}


def losses(rows, beta, counts, stress=False):
    out = predictions(rows, beta, counts, stress)
    return {
        k: np.average((v - rows[:, 0]) ** 2, weights=counts, axis=1)
        for k, v in out.items()
    }


def gains(mses):
    return {
        k + "_vs_" + c: 100 * (1 - mses[k] / v)
        for k in ("dutch", "both")
        for c, v in mses.items()
        if k != c
    }


def evaluate(rows, beta, flags=None):
    n = len(rows)
    pred = predictions(rows, beta, np.ones((1, n)), flags is not None)
    e = {k: v[0] - rows[:, 0] for k, v in pred.items()}
    mses = {k: np.mean(v * v) for k, v in e.items()}
    out = {
        "n": n,
        "rmse_bp": {k: np.sqrt(v) for k, v in mses.items()},
        "mae_bp": {k: np.mean(abs(v)) for k, v in e.items()},
        "gain_pct": gains(mses),
    }
    if flags is not None:
        out["excluded_group_rmse_bp"] = {
            k: np.sqrt(np.mean(v[flags] ** 2)) for k, v in e.items()
        }
        deleted = gains(losses(rows, beta, 1.0 - np.eye(n), True))
        out["delete_one_range"] = {k: [min(v), max(v)] for k, v in deleted.items()}
        draws = np.random.default_rng(1025).multinomial(n, np.full(n, 1 / n), size=2000)
        chunks = [
            gains(losses(rows, beta, batch, True))
            for batch in np.array_split(draws, 125)
        ]
        out["refit_bootstrap_pct"] = {
            k: list(np.percentile(np.concatenate([t[k] for t in chunks]), [2.5, 97.5]))
            for k in chunks[0]
        }
        extras = {"age_terms", "child_only", "age_ridge", "age_quad", "mean_z"}
        extra = {}
        for key, v in out.items():
            if not isinstance(v, dict):
                continue
            extra[key] = {k: v.pop(k) for k in list(v) if any(x in k for x in extras)}
        extra["share_squared_error"] = float(
            np.sum(e["dutch"][flags] ** 2) / np.sum(e["dutch"] ** 2)
        )
        extra["mismatch_rmse_bp"] = mismatch(rows, beta[0])
        out["after"] = extra
    return out


def mismatch(rows, slopes):
    loss = []
    for i, row in enumerate(rows):
        train = np.delete(rows, i, axis=0)
        mu = train.mean(axis=0)
        scale = train.std(axis=0)
        age = [1, 4, 5]
        squared = np.sum(((train[:, age] - row[age]) / scale[age]) ** 2, axis=1)
        # Fractional credit to all tied candidates at the fifth distance.
        cutoff = np.sort(squared)[4]
        tie = squared == cutoff
        weights = (squared < cutoff).astype(float)
        weights[tie] = (5 - weights.sum()) / tie.sum()
        z = (row - mu) / scale
        parents = (train[:, 2:4] - mu[2:4]) / scale[2:4]
        estimates = mu[0] + scale[0] * (
            z[age] @ slopes[[0, 3, 4]] + parents @ slopes[1:3]
        )
        loss.append(np.average((estimates - row[0]) ** 2, weights=weights))
    return np.sqrt(np.mean(loss))


def study(directory, download=False):
    if hashlib.sha256((HERE / "TRIOS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Trio plan changed")
    if hashlib.sha256((HERE / "ROBUST.md").read_bytes()).hexdigest() != ROBUST:
        raise ValueError("Trio sensitivity plan changed")
    beta, aged, flags, tech, all_rows = load(directory, download)
    return {
        "plan": PLAN,
        "sensitivity_plan": ROBUST,
        "primary": evaluate(aged, beta, flags),
        "selected": evaluate(aged[~flags], beta),
        "technical": evaluate(tech, beta),
        "no_age": evaluate(all_rows, beta),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    result = (
        json.dumps(
            clean(study(opts.directory, opts.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "trios.json"
    if opts.check:
        if result != path.read_text():
            raise SystemExit("Trio scores changed")
        print("Trio scores match.")
    else:
        path.write_text(result)
