"""Influence, magnitude and measurement-scale sensitivity of the two-site forecasts."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from .evaluate import HERE, m, panel, read

PLAN = "705b026733aaaac2ce4029ab2ecb86df20af7561e0a43f476bf0b6be7924e747"


def target(q, magnitude):
    rate = q.rates(True)[:, 2] * 100
    return abs(rate) if magnitude else rate


def predict(a, b, z, mag, count=None, names=("history", "identity")):
    u, v = a.designs(z, True), b.designs(z, True)
    y, w = target(a, mag), a.weights(count)
    return {name: m.predict(u[name], v[name], y, a.person, w)[0] for name in names}


def advantage(errors, w):
    return float(100 * (1 - (w @ errors["identity"]) / (w @ errors["history"])))


def loss(b, mag, pred):
    t = target(b, mag)
    return {k: (v - t) ** 2 for k, v in pred.items()}


def straightforward(a, b, mag):
    def xs(q):
        return {
            "second": q.values[:, 1],
            "average": q.values[:, :2].mean(1),
            "pace": abs(q.rates(True)[:, 0]),
        }

    w = a.weights()
    y = target(a, mag)
    out = {"zero": 0.0, "constant": w @ y}
    for k, x in xs(a).items():
        t = xs(b)[k]
        intercept = w @ y
        d = x - w @ x
        out[k] = intercept + ((w * d) @ y) / (w @ (d * d)) * (t - w @ x)
    return out


def central(a, b, z, mag, keys):
    w = b.weights()
    pred = predict(a, b, z, mag, names=("history", "identity", "level"))
    pred.update(straightforward(a, b, mag))
    err = loss(b, mag, pred)
    per = np.stack(
        [np.bincount(b.person, weights=w * err[k]) for k in ("history", "identity")]
    )
    delta = per[0] - per[1]
    base, full = per.sum(1, keepdims=True) - per
    leave = 100 * (1 - full / base)
    training = []
    for i in range(a.size):
        p = predict(a, b, z, mag, (np.arange(a.size) != i).astype(float))
        training.append(advantage(loss(b, mag, p), w))
    by_group = {}
    for g in np.argsort(-np.bincount(b.group))[:3]:
        keep = b.group != g
        parts = np.bincount(b.person[keep], minlength=b.size)
        by_group[keys[g]] = advantage(
            err,
            np.divide(
                keep,
                parts[b.person],
                out=np.zeros(len(keep)),
                where=parts[b.person] > 0,
            ),
        )
    return {
        "people": b.size,
        "gain": advantage(err, w),
        "mean_absolute_error": {k: float(w @ np.sqrt(v)) for k, v in err.items()},
        "mse": {k: float(w @ v) for k, v in err.items()},
        "better": int((delta > 0).sum()),
        "largest_share": float(abs(delta).max() / abs(delta).sum()),
        "trimmed": float(leave[abs(delta).argmax()]),
        "omit_test": [float(leave.min()), float(leave.max())],
        "omit_train": [min(training), max(training)],
        "omit_group": by_group,
    }


def shift(panel, rng):
    v = panel.values[:, 1]
    bin_id = np.searchsorted(np.percentile(v, [25, 50, 75]), v)
    group = panel.group.copy()
    for j in np.unique(bin_id):
        mask = bin_id == j
        group[mask] = rng.permutation(group[mask])
    return replace(panel, group=group)


def build(folder, download=False, progress=False):
    if sha256((HERE / "SCALE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    keys, z, people = read(folder, download)
    cohorts = [panel(r, keys) for r in people]
    revised = [
        {k: {age: (v[2], v[1], v[2]) for age, v in r.items()} for k, r in p.items()}
        for p in people[1]
    ]
    recount = [cohorts[0], panel(revised, keys)]
    result = {"plan": PLAN, "recount_people": recount[1].size}
    for mag, name in enumerate(["change", "magnitude"]):
        rng = np.random.default_rng(28600)
        d = result[name] = {}
        history = []
        for i, label in enumerate(["us", "italy"]):
            a, b = cohorts[i], cohorts[1 - i]
            d[label] = central(a, b, z, mag, keys)
            history.append(predict(a, b, z, mag, names=["history"]))
            if progress:
                print(label, name, d[label], flush=True)
            a, b = recount[i], recount[1 - i]
            d[label]["recount"] = advantage(
                loss(b, mag, predict(a, b, z, mag)), b.weights()
            )
        gains = [d[site]["gain"] for site in ("us", "italy")]
        obs = np.r_[gains, np.mean(gains)]
        boot = []
        null = []
        for t in range(500):
            cnt = [
                np.bincount(rng.integers(q.size, size=q.size), minlength=q.size)
                for q in cohorts
            ]
            est = []
            for i in range(2):
                a, b = cohorts[i], cohorts[1 - i]
                p = predict(a, b, z, mag, cnt[i])
                est.append(advantage(loss(b, mag, p), b.weights(cnt[1 - i])))
            boot.append([*est, np.mean(est)])
            if t == 499:
                break
            swapped = [shift(q, rng) for q in cohorts]
            est = []
            for i in range(2):
                a, b = swapped[i], swapped[1 - i]
                p = {**history[i], **predict(a, b, z, mag, names=["identity"])}
                est.append(advantage(loss(b, mag, p), b.weights()))
            null.append([*est, np.mean(est)])
        d["joint"] = {"gain": float(obs[2])}
        for j, site in enumerate(["us", "italy", "joint"]):
            d[site]["interval"] = np.percentile(
                np.array(boot)[:, j], [2.5, 97.5]
            ).tolist()
            d[site]["tail"] = float((1 + (np.array(null)[:, j] >= obs[j]).sum()) / 500)
        d["passes"] = d["joint"]["tail"] < 0.05 and all(
            r["gain"] >= 5
            and min(r["interval"][0], r["omit_test"][0], r["omit_train"][0]) > 0
            and r["mean_absolute_error"]["identity"]
            < r["mean_absolute_error"]["history"]
            for r in [d["us"], d["italy"]]
        )
    return result
