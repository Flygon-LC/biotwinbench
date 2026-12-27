"""Custodian-side paired comparison. No network or individual output."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HEADER = ["key", "age", "male", "length", "naive_pct", "activity", "later"]
MODELS = ("repeat", "linear", "clinical", "activity", "curves", "interaction")


def read(path):
    people = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f, strict=True)
        if next(r, None) != HEADER:
            raise ValueError("header")
        for row in r:
            if len(row) != len(HEADER):
                raise ValueError("width")
            alias = row[0].strip()
            if not alias or alias in people:
                raise ValueError("alias")
            try:
                people[alias] = list(map(float, row[1:]))
            except ValueError:
                raise ValueError("numeric fields required") from None
    order = sorted(
        people, key=lambda k: hashlib.sha256(("btb48/" + k).encode()).digest()
    )
    return np.array([people[k] for k in order])


def features(train, test):
    """Standardization uses the fitting rows including resampling multiplicities."""

    def scale(a, b):
        s = a.std(0)
        mu = a.mean(0)
        s[s < 1e-10] = 1
        return (a - mu) / s, (b - mu) / s

    def expand(a):
        return np.column_stack(
            [a[:, :4], a[:, [0, 2, 3]] ** 2, a[:, 4], a[:, 4] ** 2, a[:, 3] * a[:, 4]]
        )

    x, z = scale(train, test)
    return scale(expand(x), expand(z))


def predict(train, test, y):
    if train[:, 2].std() < 1e-10:
        raise ValueError("no variation in length")
    x, v = features(train, test)
    target = y - y.mean()
    linear = y.mean() + v[:, 2] * (x[:, 2] @ target) / len(y)
    gram = x.T @ x + 0.1 * len(y) * np.eye(x.shape[1])
    rhs = x.T @ target

    def ridge(k):
        return y.mean() + v[:, :k] @ np.linalg.solve(gram[:k, :k], rhs[:k])

    return np.column_stack([test[:, 2], linear, *[ridge(k) for k in range(7, 11)]])


def errors(data, draw):
    x = data[:, :5].copy()
    x[:, 4] = np.log1p(x[:, 4])
    y = data[:, -1]
    result = np.empty((len(draw), len(MODELS)))
    for fold in range(5):
        mask = draw % 5 == fold
        if not mask.any():
            continue
        idx = draw[~mask]
        result[mask] = predict(x[idx], x[draw[mask]], y[idx]) - y[draw[mask], None]
    return result


def run(data, *, synthetic=False):
    n = len(data)
    if n < 50 or data.shape != (n, 6) or not np.isfinite(data).all():
        raise ValueError("complete pairs required")
    age, sex, length, naive, activity, later = data.T
    if (
        (age <= 0).any()
        or not np.isin(sex, [0, 1]).all()
        or (length <= 0).any()
        or (later <= 0).any()
        or (naive < 0).any()
        or (naive > 100).any()
        or (activity < 0).any()
    ):
        raise ValueError("range")
    e = errors(data, np.arange(n))
    mae = np.abs(e).mean(0)
    loss = (e**2).mean(0)
    rng = np.random.default_rng(4809)
    draws = np.array(
        [(errors(data, i) ** 2).mean(0) for i in rng.integers(n, size=(1000, n))]
    )

    def change(a, b):
        if loss[a] <= 0 or np.min(draws[:, a]) <= 0:
            raise ValueError("zero reference loss")
        return {
            "gain": 100 * (1 - loss[b] / loss[a]),
            "range": np.percentile(
                100 * (1 - draws[:, b] / draws[:, a]), [2.5, 97.5]
            ).tolist(),
        }

    primary = change(2, 3)
    return {
        "source": "synthetic rehearsal only"
        if synthetic
        else "local input, pending custodian review",
        "complete_pairs": n,
        "mse": dict(zip(MODELS, loss.tolist(), strict=True)),
        "mae": dict(zip(MODELS, mae.tolist(), strict=True)),
        "activity_vs_clinical": primary,
        "interaction_vs_curves": change(4, 5),
        "activity_criterion_met": bool(
            loss[3] < min(loss[:3]) and primary["range"][0] > 0 and mae[3] < mae[2]
        ),
    }


def invented():
    rng = np.random.default_rng(4808)
    n = 140
    age = rng.uniform(30, 80, n)
    length = rng.uniform(5, 8, n)
    naive = rng.uniform(10, 70, n)
    activity = rng.uniform(0, 60, n)
    later = length + np.log1p(activity) + rng.normal(0, 0.2, n)
    return np.column_stack(
        [age, rng.integers(2, size=n), length, naive, activity, later]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--local", type=Path)
    args = p.parse_args()
    try:
        report = run(
            invented() if args.rehearse else read(args.local), synthetic=args.rehearse
        )
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error, np.linalg.LinAlgError):
        p.exit(
            1,
            "Check the private input, eligibility, units and variation locally. No results released.\n",
        )
