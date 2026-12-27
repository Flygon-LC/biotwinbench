"""Survey-to-survey survival transfer with paired ablations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_survival import (
    MODELS,
    PENALTIES,
    Reference,
    features,
    pair,
    predict,
)
from studies.telomere.recovery.evaluate import clean

from .sources import load

HERE = Path(__file__).parent
PLAN = "82251d86a8ffa751e44c23e8458ee29b856cdf8d72f30cc0f76a30f001f7c31a"


def folds(units):
    ids, idx = np.unique(units, axis=0, return_inverse=True)
    return (np.random.default_rng(905).permutation(len(ids)) % 5)[idx.reshape(-1)]


def resample(units, reps, rng):
    ids, j = np.unique(units, axis=0, return_inverse=True)
    weights = np.zeros((reps, len(ids)), int)
    for s in np.unique(ids[:, 0]):
        k = np.where(ids[:, 0] == s)[0]
        weights[:, k] = rng.multinomial(len(k), np.full(len(k), 1 / len(k)), size=reps)
    return weights[:, j.reshape(-1)]


def tune(panel, y):
    err = np.zeros((len(MODELS), len(PENALTIES)))
    groups = folds(panel.unit)
    for k in range(5):
        split = groups == k
        ref = Reference.fit(panel.x[~split])
        a, b = ref.values(panel.x[~split]), ref.values(panel.x[split])
        for i, m in enumerate(MODELS):
            f, _ = pair(a, b, y[~split], m)
            for j, p in enumerate(PENALTIES):
                q, _ = f(p)
                err[i, j] += np.sum((q - y[split]) ** 2)
    return {k: PENALTIES[i] for k, i in zip(MODELS, err.argmin(1))}


def estimate(train, test, y, penalties):
    ref = Reference.fit(train)
    a, b = ref.values(train), ref.values(test)
    preds = {}
    params = {}
    for k, p in penalties.items():
        f, scale = pair(a, b, y, k)
        preds[k], beta = f(p)
        params[k] = (beta, *scale)
    return preds, params, b


def scores(pred, y, weight):
    return {
        k: np.average(((v - y) ** 2).mean(1), weights=weight) for k, v in pred.items()
    }


def alignment(b, train, test, params, preds):
    ref = Reference.fit(train.x)
    demo = ref.demographics
    demographic_mean = demo.mean(0)
    logs = np.log(ref.ratios)
    demographic_slope = np.linalg.lstsq(
        demo - demographic_mean, logs - logs.mean(), rcond=None
    )[0]
    reference = np.sort(logs - (demo - demographic_mean) @ demographic_slope)

    def short(logs):
        adjusted = logs - (b[:, :2] - demographic_mean) @ demographic_slope
        return 1 - (
            np.searchsorted(reference, adjusted - 1e-12)
            + np.searchsorted(reference, adjusted + 1e-12, side="right")
        ) / (2 * len(reference))

    np.testing.assert_allclose(short(b[:, 17]), b[:, 18], atol=1e-12)

    rng = np.random.default_rng(20261006)
    bins = test.x[:, 0] // 5 * 2 + test.x[:, 1]
    groups = [np.where(bins == v)[0] for v in np.unique(bins)]
    y = test.y[:, :3]
    out = {}
    for name, mode, cols in [
        ("telomere", "linked", slice(17, 19)),
        ("blood", "routine", slice(5, 11)),
        ("chemistry", "routine", slice(11, 17)),
    ]:
        beta, mu, sd = params[mode]

        def forecast(a, mode=mode, beta=beta, mu=mu, sd=sd):
            z = features(a, mode, 3)
            v = beta[:3] + ((z - mu) / np.where(sd > 1e-10, sd, 1)) @ beta[3:]
            return predict(v.reshape(-1, 1), np.ones(1), 3)

        np.testing.assert_allclose(forecast(b), preds[mode], atol=1e-10)
        base = np.mean((preds[mode] - y) ** 2)
        delta = []
        moved = []
        v = b.copy()
        for _ in range(999):
            idx = np.arange(len(v))
            for group in groups:
                idx[group] = rng.permutation(group)
            v[:, cols] = b[idx, cols]
            if name == "telomere":
                moved.append(np.mean((forecast(v) - y) ** 2) - base)
                v[:, 18] = short(v[:, 17])
            delta.append(np.mean((forecast(v) - y) ** 2) - base)
        if moved:
            out["precomputed_rank"] = {
                "worse": int(np.sum(np.array(moved) > 1e-12)),
                "range": np.quantile(moved, [0.025, 0.5, 0.975]).tolist(),
            }
        out[name] = {
            "worse": int(np.sum(np.array(delta) > 1e-12)),
            "range": np.quantile(delta, [0.025, 0.5, 0.975]).tolist(),
        }
    return out


def fit(train, test):
    y = train.y[:, :3]
    penalties = tune(train, y)
    preds, params, b = estimate(train.x, test.x, y, penalties)
    end = tune(train, train.y[:, 3:])
    last = estimate(train.x, test.x, train.y[:, 3:], end)[0]
    target = test.y[:, :3]
    results = {}
    for k, v in preds.items():
        loss = (v - target) ** 2
        results[k] = {
            "penalty": penalties[k],
            "error": loss.mean(0).tolist(),
            "average": loss.mean(),
            "weighted": np.average(loss.mean(1), weights=test.weight),
            "predicted": v.mean(0).tolist(),
            "age": [
                loss[mask].mean() for mask in [test.x[:, 0] < 60, test.x[:, 0] >= 60]
            ],
            "end_penalty": end[k],
            "end_error": np.mean((last[k] - test.y[:, 3:]) ** 2),
        }
    return results, preds, params, b, penalties


CONTRASTS = (
    [
        ("linked", k)
        for k in (
            "flex",
            "routine_rank",
            "routine_raw",
            "flex_raw",
            "linked_raw",
            "routine",
        )
    ]
    + [("routine", k) for k in ("blood", "chemistry", "background")]
    + [
        ("routine_rank", "routine"),
        ("rank", "background"),
        ("flex_raw", "flex"),
        ("flex", "routine"),
    ]
)


def compare(train, test, pred, penalty):
    rng = np.random.default_rng(90315)
    bt = resample(test.unit, 2000, rng)
    wt = resample(train.unit, 200, rng)
    ws = resample(test.unit, 200, rng)
    target = test.y[:, :3]
    results = []
    for i, w in enumerate(wt):
        ids = np.repeat(np.arange(len(train.x)), w)
        p = estimate(train.x[ids], test.x, train.y[ids, :3], penalty)[0]
        results.append(scores(p, target, ws[i]))
    out = {}
    for k, j in CONTRASTS:
        delta = (((pred[j] - target) ** 2) - ((pred[k] - target) ** 2)).mean(1)
        samp = bt @ delta / bt.sum(1)
        drop = [delta[test.unit[:, 0] != i].mean() for i in np.unique(test.unit[:, 0])]
        refit = np.array([z[j] - z[k] for z in results])

        def limits(v):
            return np.quantile(v, [0.025, 0.5, 0.975]).tolist()

        out[k + "-over-" + j] = {
            "gain": delta.mean(),
            "interval": limits(samp),
            "refit": limits(refit),
            "omit": [min(drop), max(drop)],
        }
    return out


def analyze(path, download=False):
    train, test = load(path, download)
    primary, pred, params, b, penalties = fit(train, test)
    reverse = fit(test, train)[0]
    links = alignment(b, train, test, params, pred)
    diffs = compare(train, test, pred, penalties)

    def passes(k):
        return (
            diffs["linked-over-" + k]["interval"][0] > 0
            and primary["linked"]["weighted"] < primary[k]["weighted"]
            and reverse["linked"]["average"] < reverse[k]["average"]
            and all(np.array(primary["linked"]["error"]) < primary[k]["error"])
            and links["telomere"]["worse"] >= 950
        )

    return {
        "plan": PLAN,
        "cycles": [
            {
                "eligible": p.eligible,
                "n": len(p.x),
                "strata": len(np.unique(p.unit[:, 0])),
                "units": len(np.unique(p.unit, axis=0)),
                "observed": p.y.mean(0).tolist(),
            }
            for p in (train, test)
        ],
        "forward": primary,
        "reverse": reverse,
        "paired": diffs,
        "shuffles": links,
        "primary_pass": bool(passes("flex")),
        "specific_pass": bool(
            passes("flex")
            and all(
                diffs["linked-over-" + k]["interval"][0] > 0
                for k in ("routine_rank", "routine_raw", "flex_raw", "linked_raw")
            )
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    s = (
        json.dumps(clean(analyze(a.folder, a.download)), indent=2, allow_nan=False)
        + "\n"
    )
    if a.check:
        if (HERE / "results.json").read_text() != s:
            raise SystemExit("Replay mismatch")
        print("Survival forecasts matched.")
    else:
        print(s, end="")
