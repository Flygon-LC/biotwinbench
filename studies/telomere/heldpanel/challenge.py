"""Commit to a complete rank batch before observing the C-circle outcome file."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .evaluate import HERE, gain, ranges
from .reverse import performance

PIN = "834940bbcbd66faa89dcffa3a67a778b7ed7769ab9a0eeb22a0cc252d3df6de6"


def read(path, fields):
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        it = csv.reader(f, strict=True)
        if next(it, None) != fields:
            raise ValueError("Unexpected columns or order")
        rows = {}
        for row in it:
            if len(row) != len(fields) or any(
                not v.isascii() or not v.isdecimal() or len(v) > 9 for v in row
            ):
                raise ValueError("Use unsigned integer codes only")
            i, *values = map(int, row)
            if i in rows:
                raise ValueError("Duplicate case")
            rows[i] = values
    if len(rows) < 2:
        raise ValueError("Need a batch")
    return rows


def forecast(path):
    data = read(path, ["case", "type", "order", "activity"])
    model = (HERE / "reverse.json").read_bytes()
    if sha256(model).hexdigest() != PIN:
        raise ValueError("Model changed")
    coefs = json.loads(model)["forward"]["parameters"]
    ids = sorted(data)
    h, order, activity = np.array([data[k] for k in ids]).T
    if not np.isin(activity, [0, 1]).all():
        raise ValueError("Activity must be 0 or 1")
    x = np.column_stack([(rankdata(order) - 0.5) / len(ids), activity])
    pred = {}
    for name, cols in [("activity", [1]), ("content", [0]), ("both", [0, 1])]:
        b = coefs[name]
        pred[name] = expit(b[0] + x[:, cols] @ b[1:])
    # Commit to raw codes, the model, protocol, scoring implementation and all predictions.
    digest = sha256(model)
    for f in ["CHALLENGE.md", "challenge.py", "reverse.py", "evaluate.py"]:
        digest.update((HERE / f).read_bytes())
    digest.update(json.dumps(sorted(data.items())).encode())
    for scores in pred.values():
        digest.update(np.round(scores, 11).astype("<f8").tobytes())
    return digest.hexdigest(), ids, h, pred


def score(path, commit, outcomes, draws=4000):
    signature, ids, h, pred = forecast(path)
    if signature != commit:
        raise ValueError("Inputs, model or scoring code changed")
    labels = read(outcomes, ["case", "circle"])
    if set(labels) != set(ids):
        raise ValueError("Outcome roster changed")
    y = np.array([labels[i][0] for i in ids], float)
    if set(y) != {0, 1}:
        raise ValueError("Need both classes and binary labels")
    obs = {k: performance(y, p, h) for k, p in pred.items()}
    if not obs["both"]["pairs"]:
        raise ValueError("No same-type positive and negative comparisons")
    rng = np.random.default_rng(8534)
    bins = [np.flatnonzero(h == v) for v in np.unique(h)]
    samples = {k: [] for k in ["content", "activity"]}
    for _ in range(draws):
        idx = np.concatenate([rng.choice(b, len(b)) for b in bins])
        errors = {k: np.mean((y[idx] - p[idx]) ** 2) for k, p in pred.items()}
        for name, values in samples.items():
            values.append(gain(errors[name], errors["both"]))
    checks = {}
    for k, sample in samples.items():
        observed = gain(obs[k]["brier"], obs["both"]["brier"])
        interval = ranges(sample)
        matched = obs["both"]["within"] - obs[k]["within"]
        checks[k] = {
            "gain": observed,
            "line_95": interval,
            "within_delta": matched,
            "passes": bool(observed > 5 and interval[0] > 0 and matched > 0),
        }
    return {
        "commitment": signature,
        "n": len(y),
        "positives": int(y.sum()),
        "models": obs,
        "comparisons": checks,
        "passes": all(d["passes"] for d in checks.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--commit")
    p.add_argument("--outcomes", type=Path)
    args = p.parse_args()
    if args.commit is None and args.outcomes is None:
        print(forecast(args.inputs)[0])
    elif args.commit and args.outcomes:
        print(
            json.dumps(
                score(args.inputs, args.commit, args.outcomes),
                indent=2,
                allow_nan=False,
            )
        )
    else:
        p.error("Supply both the original commitment and outcomes or neither")


if __name__ == "__main__":
    main()
