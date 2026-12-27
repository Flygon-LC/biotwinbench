"""Three later cycles with only the routine measurements."""

import argparse
import hashlib
import json

import numpy as np

from biotwinbench.simulators.telomere_survival import (
    PENALTIES,
    ROUTINE,
    routine_design,
    routine_pair,
)

from .evaluate import HERE, clean, folds, resample
from .sources import load

PLAN = "ba6ba031f43d8357d461ad4da6e6ad035131b0a68a3c216e13cbb244385da7a6"
SINGLE = (
    "blood",
    "chemistry",
    "blood_flex",
    "chemistry_flex",
    "blood_hinge",
    "chemistry_hinge",
)
CONTRASTS = (
    [("flex", m) for m in SINGLE]
    + [("interaction", m) for m in ("flex", "routine_hinge")]
    + [("flex", "background"), ("routine", "blood"), ("routine", "chemistry")]
)


def tune(panel):
    groups = folds(panel.unit)
    loss = np.zeros((len(ROUTINE), 3))
    for i in range(5):
        idx = groups == i
        a, b = routine_design(panel.x[~idx], panel.x[idx])
        for j, m in enumerate(ROUTINE):
            f = routine_pair(a, b, panel.y[~idx], m)
            for k, p in enumerate(PENALTIES):
                loss[j, k] += np.sum((f(p)[0] - panel.y[idx, :3]) ** 2)
    return {m: PENALTIES[j] for m, j in zip(ROUTINE, loss.argmin(1))}


def forecast(train, targets, penalties):
    n = np.cumsum([len(p.x) for p in targets])[:-1]
    a, b = routine_design(train.x, np.vstack([p.x for p in targets]))
    values = {}
    for m, penalty in penalties.items():
        pred, project = routine_pair(a, b, train.y, m)(penalty)
        values[m] = np.split(pred[:, :2], n)
        if m == "flex":
            fn = project
    return values, fn, np.split(b, n)


def summary(test, pred):
    return {
        m: {
            "brier": np.mean((q - test.y[:, :2]) ** 2, axis=0).tolist(),
            "predicted": q.mean(0).tolist(),
            "weighted": np.average(
                np.mean((q - test.y[:, :2]) ** 2, axis=1), weights=test.weight
            ),
            "age": [
                np.mean((q[mask] - test.y[mask, :2]) ** 2)
                for mask in [test.x[:, 0] < 60, test.x[:, 0] >= 60]
            ],
        }
        for m, q in pred.items()
    }


def shuffle(test, x, fn, rng):
    bins = test.x[:, 0] // 5 * 2 + test.x[:, 1]
    groups = [np.flatnonzero(bins == v) for v in np.unique(bins)]
    base = np.mean((fn(x)[:, :2] - test.y[:, :2]) ** 2)
    result = {}
    for s, cols in [("blood", slice(5, 11)), ("chemistry", slice(11, 17))]:
        gaps = []
        shuffled = x.copy()
        for _ in range(999):
            for g in groups:
                shuffled[g, cols] = x[rng.permutation(g), cols]
            gaps.append(np.mean((fn(shuffled)[:, :2] - test.y[:, :2]) ** 2) - base)
        result[s] = {
            "worse": int(np.sum(np.array(gaps) > 1e-12)),
            "median": np.median(gaps),
        }
    return result


def compare(train, targets, pred, other, penalties):
    rng = np.random.default_rng(158703)
    target_weights = [resample(t.unit, 2000, rng) for t in targets]
    training = resample(train.unit, 200, rng)
    rerun = []
    for i, w in enumerate(training):
        subset = train.subset(np.repeat(np.arange(len(w)), w))
        current = forecast(subset, targets, penalties)[0]
        rerun.append(
            {
                m: np.mean(
                    [
                        np.average(((q - t.y[:, :2]) ** 2).mean(1), weights=wt[i])
                        for q, t, wt in zip(v, targets, target_weights)
                    ]
                )
                for m, v in current.items()
            }
        )
    out = {}
    for k, j in CONTRASTS:

        def errors(src, k=k, j=j):
            return [
                (b - t.y[:, :2]) ** 2 - (a - t.y[:, :2]) ** 2
                for a, b, t in zip(src[k], src[j], targets)
            ]

        e = errors(pred)
        means = np.array([v.mean() for v in e])
        reps = np.mean(
            [(w @ v.mean(1)) / w.sum(1) for w, v in zip(target_weights, e)], axis=0
        )
        refit = [r[j] - r[k] for r in rerun]
        omit = []
        for t, v in zip(targets, e):
            for key in np.unique(t.unit[:, 0]):
                omit.append(
                    means.mean() + (v[t.unit[:, 0] != key].mean() - v.mean()) / len(e)
                )

        def limits(a):
            return np.quantile(a, [0.025, 0.5, 0.975]).tolist()

        age = [
            np.mean([v[(t.x[:, 0] < 60) == young].mean() for t, v in zip(targets, e)])
            for young in (True, False)
        ]
        wt = np.mean(
            [np.average(v.mean(1), weights=t.weight) for v, t in zip(e, targets)]
        )
        secondary = np.mean([v.mean() for v in errors(other)])
        horizons = np.mean([v.mean(0) for v in e], axis=0)
        out[k + "-over-" + j] = {
            "mean": means.mean(),
            "cycles": means.tolist(),
            "weighted": wt,
            "second": secondary,
            "age": age,
            "horizons": horizons.tolist(),
            "interval": limits(reps),
            "refit": limits(refit),
            "omit": [min(omit), max(omit)],
            "passed": bool(
                min(means) > 0
                and min(horizons) > 0
                and limits(reps)[0] > 0
                and wt > 0
                and secondary > 0
            ),
        }
    return out


def analyze(folder, download=False):
    train, second = load(folder, download)
    targets = load(folder, download, later=True)
    p, q = tune(train), tune(second)
    old = json.loads((HERE / "results.json").read_text())
    for choice, side in [(p, "forward"), (q, "reverse")]:
        for k in ("background", "routine", "blood", "chemistry", "flex"):
            if choice[k] != old[side][k]["penalty"]:
                raise ValueError("Mismatch with original tuning")
    pred, fn, b = forecast(train, targets, p)
    other = forecast(second, targets, q)[0]
    rng = np.random.default_rng(165024)
    results = []
    for i, t in enumerate(targets):
        results.append(
            {
                "year": 2003 + 2 * i,
                "eligible": t.eligible,
                "n": len(t.x),
                "observed": t.y[:, :2].mean(0).tolist(),
                "strata": len(np.unique(t.unit[:, 0])),
                "units": len(np.unique(t.unit, axis=0)),
                "shuffles": shuffle(t, b[i], fn, rng),
                "models": summary(t, {k: v[i] for k, v in pred.items()}),
                "second": summary(t, {k: v[i] for k, v in other.items()}),
            }
        )
    diffs = compare(train, targets, pred, other, p)
    specific = all(r["worse"] >= 950 for d in results for r in d["shuffles"].values())
    return {
        "plan": PLAN,
        "penalties": p,
        "secondary": q,
        "cycles": results,
        "paired": diffs,
        "panels_pass": specific
        and all(diffs["flex-over-" + k]["passed"] for k in SINGLE),
        "interactions_pass": all(
            diffs["interaction-over-" + k]["passed"] for k in ("flex", "routine_hinge")
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if hashlib.sha256((HERE / "REPLICATION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    s = (
        json.dumps(clean(analyze(a.folder, a.download)), indent=2, allow_nan=False)
        + "\n"
    )
    if a.check:
        if (HERE / "later.json").read_text() != s:
            raise SystemExit("Later replay mismatch")
        print("Three later survey checks matched.")
    else:
        print(s, end="")
