"""Characterize failure of within-study transfer under fixed sensitivity checks."""

import argparse
import json
from hashlib import sha256
from itertools import combinations, product

import numpy as np

from biotwinbench.simulators import telomere_continuity as m

from . import sources
from .replay import HERE, normalize

SPEC = "f18d66587e9f3a18a98a3ff0cdd095a60f40a8827bb78c2f3c4d894072dcecbb"


def pairs(baseline, strata):
    # Only covariates, source-trained predictions and final diagnostic strata
    # enter matching. The latter are unavailable to the forecasting models.
    result = []
    for level in np.unique(strata):
        group = np.flatnonzero(strata == level)
        order = group[np.argsort(baseline[group], kind="stable")]

        def make(g):
            return g.reshape(-1, 2)

        def cost(g):
            return abs(np.diff(baseline[make(g)], axis=1)).sum()

        if len(order) % 2:
            order = min((np.delete(order, i) for i in range(len(order))), key=cost)
        result.extend(make(order))
    return np.asarray(result, dtype=int).reshape(-1, 2)


def expected(error, groups):
    """Exact expected Brier score if each measurement is permuted within group."""
    matches = groups[:, None] == groups[None, :]
    return ((matches * error).sum(1) / matches.sum(1)).mean()


def swaps(baseline, errors, strata):
    blocks = pairs(baseline, strata)
    if len(blocks) > 18:
        raise ValueError("Too many pairs for enumeration")
    i, j = blocks.T
    delta = errors[i, j] + errors[j, i] - errors[i, i] - errors[j, j]
    changes = np.array([0.0])
    for change in delta:
        changes = np.hstack((changes, changes + change))
    score = errors.diagonal().mean() + changes / len(errors)
    return {
        "pairs": len(i),
        "assignments": len(changes),
        "as_good": int(np.sum(changes <= 1.0e-12)),
        "mean_loss": score.mean(),
        "median_loss": np.median(score),
        "min": score.min(),
        "max": score.max(),
    }


def scores(pred, y):
    p = np.clip(pred, 1.0e-14, 1 - 1.0e-14)
    diff = pred[y == 1, None] - pred[y == 0][None, :]
    return {
        "auc": ((diff > 0) + 0.5 * (diff == 0)).mean(),
        "brier": np.mean((pred - y) ** 2),
        "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)),
        "centered": np.var(pred - y),
        "bias": np.mean(pred - y),
    }


def ranges(values):
    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "wins": int(np.sum(np.asarray(values) > 0)),
    }


def transfer(p):
    age, c, h, t, dx = p.age, p.cognition, p.stage, p.length[:, 0], p.diagnosis
    x = np.column_stack([age, c[:, 0], h[:, 0]])
    baseline = (dx != "control") & np.isfinite(x).all(1) & np.isfinite(t)
    pd = dx == "PD"
    source = baseline & pd & np.isfinite(c[:, 3])
    tar = baseline & ~pd
    y = (c[:, 3] == 2).astype(float)

    def predict(history, marker, tt=tar, tr=source, outcome=y, lam=2.0, matrix=False):
        a, b = history[tr], history[tt]
        if matrix:
            b = np.repeat(b, len(b), axis=0)
        if marker:
            a = np.column_stack([a, t[tr]])
            z = np.tile(t[tt], int(tt.sum())) if matrix else t[tt]
            b = np.column_stack([b, z])
        design = np.vstack([a, b])
        labels = np.concatenate([outcome[tr], np.zeros(len(b))])
        train = np.arange(len(labels)) < len(a)
        return m.logistic_fit(
            design, labels, train, ~train, np.ones((1, len(labels))), lam
        )[0]

    base = predict(x, False)
    mat = predict(x, True, matrix=True).reshape(len(base), -1)
    if not np.allclose(mat.diagonal(), predict(x, True), rtol=0.0, atol=1.0e-10):
        raise ValueError("Predictions changed with permutation layout")
    seen = np.isfinite(c[tar, 3])
    Y = y[tar]
    labels = dx[tar][seen]
    strata = np.char.add(labels, c[tar, 0][seen].astype(int).astype(str))

    def gain(a, b, z):
        return 100 * (1 - ((z - b) ** 2).sum() / ((z - a) ** 2).sum())

    completions = []
    for v in product([0, 1], repeat=int((~seen).sum())):
        z = Y.copy()
        z[~seen] = v
        completions.append(gain(base, mat.diagonal(), z))
    error = (mat[np.ix_(seen, seen)] - Y[seen, None]) ** 2
    a, b, z = base[seen], mat.diagonal()[seen], Y[seen]

    def omit(k):
        return ranges(
            [
                gain(*[np.delete(arr, list(removed)) for arr in [a, b, z]])
                for removed in combinations(range(len(z)), k)
            ]
        )

    i, j = pairs(a, strata).T

    def variant(xx, lam):
        return gain(
            predict(xx, False, lam=lam)[seen], predict(xx, True, lam=lam)[seen], z
        )

    interaction = np.column_stack(
        [
            x,
            (age - 70) ** 2,
            (age - 70) * c[:, 0],
            (age - 70) * (h[:, 0] - 2),
            c[:, 0] * (h[:, 0] - 2),
        ]
    )
    other = {}
    for key, data in [("motor_year3", h[:, 2]), ("cognitive_year5", c[:, 5])]:
        ok = baseline & np.isfinite(data)
        test = ok & ~pd
        truth = (data >= (3 if key == "motor_year3" else 2)).astype(float)
        preds = [predict(x, add, test, ok & pd, truth) for add in (False, True)]
        other[key] = {
            "n": int(test.sum()),
            "train": int((pd & ok).sum()),
            "gain": gain(*preds, truth[test]),
        }
    return {
        "n": len(a),
        "train": int(source.sum()),
        "events": int(z.sum()),
        "baseline": scores(a, z),
        "linked": scores(b, z),
        "gain": gain(a, b, z),
        "one_out": omit(1),
        "two_out": omit(2),
        "completions": ranges(completions),
        "permute_any": expected(error, np.zeros(len(a))),
        "permute_diagnosis": expected(error, labels),
        "permute_status": expected(error, strata),
        "pairs": swaps(a, error, strata),
        "discordant": int((z[i] != z[j]).sum()),
        "median_risk_gap": np.median(abs(a[i] - a[j])),
        "wide_risk_gap": bool(np.any(abs(a[i] - a[j]) > 0.20)),
        "controls": {
            k: {str(lam): variant(xx, lam) for lam in [0.5, 2.0, 8.0]}
            for k, xx in [
                ("intercept", x[:, :0]),
                ("age", x[:, :1]),
                ("age_cognition", x[:, :2]),
                ("age_motor", x[:, [0, 2]]),
                ("clinical", x),
                ("expanded", interaction),
            ]
        },
        "other": other,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest() != SPEC:
        raise ValueError("Audit changed")
    doc = {"plan": SPEC, **transfer(sources.sweden(sources.verify(args.folder)))}
    output = (
        json.dumps(normalize(doc), allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    if args.check:
        if output != (HERE / "transfer.json").read_text():
            raise SystemExit("Transfer audit changed")
        print("Held-group sensitivity checks reproduced")
    else:
        print(output, end="")
