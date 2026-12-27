"""Generalization to histologies excluded from fitting. Only centered error is scored."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_contrast import (
    blocks,
    features,
    standard,
    weights,
)

from .ordering import HERE, N, write
from .sources import load


def split(d, side):
    use = (d["side"] < 2) if side != 2 else np.ones(len(d["side"]), bool)
    z = {k: v[use] for k, v in d.items()}
    group = np.char.add(np.char.add(z["hist"], "/"), z["project"])
    train, test = (
        {k: s for k, s in blocks(group).items() if (z["side"][s[0]] == side) == held}
        for held in (False, True)
    )
    if set(z["project"][np.concatenate(list(test.values()))]) & set(
        z["project"][np.concatenate(list(train.values()))]
    ):
        raise ValueError("Overlapping projects")
    return z, train, test


def predictors(d, w, penalties=None, small=False):
    # Project intercepts are irrelevant to the centered score. Remove
    # training histology means before estimation, return slopes only.
    a = features(d, w)
    cols = {k: a[k] for k in ("context", "matched", "age_pair", "basic")}
    cols["basic_host"] = np.column_stack((a["basic"], d["host"]))
    if penalties is None:
        penalties = {}
    p, t = d["basic"][:, 3:5].T
    q = 2 * (1 - p) / (2 * (1 - p) + p * t)
    h = d["host"] - w @ d["host"]
    offsets = {"dna": q * h, "cell": (1 - p) * h}
    y = d["tumor"]
    g = np.eye(len(np.unique(d["hist"])))[np.unique(d["hist"], return_inverse=True)[1]]
    mean = (g.T * w) / np.maximum(w @ g, 1.0e-15)[:, None]
    out = {}
    for k, x in cols.items():
        x = standard(x, w)
        z = x - g @ (mean @ x)
        offsets_k = {"": np.zeros_like(h)}
        if k in ("context", "matched") and not small:
            offsets_k.update(offsets)
        responses = np.column_stack([y - b for b in offsets_k.values()])
        b = np.linalg.solve(
            (z.T * w) @ z + np.eye(z.shape[1]) * penalties.get(k, 0.1),
            (z.T * w) @ responses,
        )
        for j, (name, off) in enumerate(offsets_k.items()):
            out[k + ("_" + name if name else "")] = x @ b[:, j] + off
    return out


def tune(d, train):
    path = {}
    for k, s in train.items():
        group = {v: i for v, i in train.items() if v != k}
        w = weights(group, len(d["host"]))
        for lam in [0.01, 0.1, 1.0, 10.0]:
            for model, pred in predictors(
                d,
                w,
                dict.fromkeys(
                    ["context", "matched", "age_pair", "basic", "basic_host"], lam
                ),
                True,
            ).items():
                path.setdefault(model, {}).setdefault(lam, []).append(
                    np.var(pred[s] - d["tumor"][s])
                )
    return {
        m: min(scores, key=lambda v: np.mean(scores[v])) for m, scores in path.items()
    }


def gains(v):
    def rel(a, b):
        return 100 * (1 - v[a] / v[b])

    return {
        "matched": rel("matched", "context"),
        "over_simple": rel("matched", "age_pair"),
        "basic": rel("basic_host", "basic"),
        "dna": rel("context_dna", "context"),
        "residual_dna": rel("matched_dna", "context_dna"),
        "cell": rel("context_cell", "context"),
        "residual_cell": rel("matched_cell", "context_cell"),
    }


def losses(d, test, pred, rng=None, cut=0):
    out = {}
    for k, s in test.items():
        s = s[d["basic"][s, 3] >= cut]
        if len(s) < 10:
            continue
        if rng is not None:
            s = rng.choice(s, len(s))
        e = np.array([v[s] - d["tumor"][s] for v in pred.values()])
        out[k] = dict(zip(pred, np.var(e, axis=1), strict=True))
    return out


def average(e, keys=None):
    keys = list(e) if keys is None else keys
    return {k: np.mean([e[i][k] for i in keys]) for k in e[keys[0]]}


def intervals(draws):
    return {k: np.percentile([v[k] for v in draws], [2.5, 97.5]) for k in draws[0]}


def run(all_data, side):
    d, train, test = split(all_data, side)
    n = len(d["host"])
    w = weights(train, n)
    p = predictors(d, w)
    e = losses(d, test, p)
    chosen = tune(d, train)
    tuned = predictors(d, w, chosen)
    tuned_loss = losses(d, test, tuned)
    out = {
        "n": sum(map(len, test.values())),
        "mse": average(e),
        "gain": gains(average(e)),
        "tuning": chosen,
        "tuned": gains(average(tuned_loss)),
        "by_group": {k: {"n": len(test[k]), "gain": gains(v)} for k, v in e.items()},
    }
    projects = {i: d["project"][s[0]] for i, s in test.items()}
    keys = sorted(set(projects.values()))
    out["omit"] = {
        k: gains(average(e, [i for i, v in projects.items() if v != k])) for k in keys
    }
    for cut in (0.7, 0.85):
        v = losses(d, test, p, cut=cut)
        if v:
            out[str(cut)] = {
                "n": sum(sum(d["basic"][test[k], 3] >= cut) for k in v),
                "groups": len(v),
                "gain": gains(average(v)),
            }
    rng = np.random.default_rng(4435)
    individuals = []
    studies = []
    for _ in range(N):
        rep = predictors(d, weights(train, n, rng))
        individuals.append(gains(average(losses(d, test, rep, rng))))
        indices = [
            k
            for project in rng.choice(keys, len(keys))
            for k, v in projects.items()
            if v == project
        ]
        studies.append(gains(average(e, indices)))
    out["bounds"] = intervals(individuals)
    out["test_project_bounds"] = intervals(studies)
    s = np.concatenate(list(test.values()))
    x = d["host"]
    shift = x.copy()
    shift[s] += 1
    slope = predictors(dict(d, host=shift), w)["matched"] - p["matched"]
    buckets = []
    for r in test.values():
        codes = np.floor(np.nan_to_num(d["basic"][r, 0], nan=-100) / 10) * 2 + (
            d["basic"][r, 3] >= 0.7
        )
        buckets.extend(r[i] for i in blocks(codes).values() if len(i) > 1)
    null = []
    for _ in range(999):
        x1 = x.copy()
        for j in buckets:
            x1[j] = rng.permutation(x1[j])
        pred = p["matched"] + slope * (x1 - x)
        if not null:
            np.testing.assert_allclose(
                pred, predictors(dict(d, host=x1), w)["matched"], atol=1e-9, rtol=0
            )
        ms = np.mean([np.var(pred[r] - d["tumor"][r]) for r in test.values()])
        null.append(100 * (1 - ms / out["mse"]["context"]))
    out["shuffled"] = {
        "eligible": sum(map(len, buckets)),
        "tail": (1 + sum(v >= out["gain"]["matched"] - 1e-9 for v in null)) / 1000,
        "range": np.percentile(null, [2.5, 97.5]),
    }
    print(
        side,
        out["gain"],
        out["bounds"]["matched"],
        out["test_project_bounds"]["matched"],
        flush=True,
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = load(args.folder, extend=True)
    report = {
        "plan": sha256((HERE / "NEW.md").read_bytes()).hexdigest(),
        "new": run(data, 2),
        "forward": run(data, 1),
        "reverse": run(data, 0),
    }
    write(report, "novel.json", args.check)
