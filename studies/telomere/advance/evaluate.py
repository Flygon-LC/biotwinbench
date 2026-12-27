"""Score previously published longitudinal assay observations."""

import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_advance as m

from . import sources as src

PLAN = "18dff5f66dc550521ace4270d6c3d16e2acf0b3df4db14da80c4ef3a0a7738ab"
BASE = "history histology"
MARK = " atrx promoter"
FULL = BASE + MARK
FORMS = {
    "state": "history",
    "histology": "histology",
    "base": BASE,
    "full": FULL,
    "atrx": BASE + " atrx",
    "promoter": BASE + " promoter",
    "interactions": BASE + " cross",
    "expanded": BASE + " cross" + MARK,
}


def gain(a, b):
    return 100 * (1 - np.mean(b) / np.mean(a))


def compare(a, b):
    n = len(a)
    w = np.random.default_rng(5601).multinomial(n, np.ones(n) / n, 10000)
    return [gain(a, b), *np.percentile(100 * (1 - (w @ b) / (w @ a)), [2.5, 97.5])]


def forecast(d, target=3, short=False):
    h, k, x = d[:, :3].T
    y = m.encode(d[:, target], 4)
    u = m.inputs(x, h, k)
    pred = {
        name: m.nested(m.design(u, f), y)
        for name, f in FORMS.items()
        if not short or name in ["base", "full", "state", "interactions", "expanded"]
    }
    pred.update(repeat=m.encode(x, 4), mean=m.prevalence(y))
    return y, pred, {k: m.brier(y, p) for k, p in pred.items()}


def four(d, target=3):
    y, p, e = forecast(d, target)
    out = {
        "samples": len(d),
        "scores": {k: v.mean() for k, v in e.items()},
        "gains": {
            k: compare(e[k], e["expanded" if k == "interactions" else "full"])
            for k in ["mean", "repeat", "state", "base", "interactions"]
        },
        "single": {k: compare(e["base"], e[k]) for k in ("atrx", "promoter")},
    }
    for label, cols in [("tel", [2, 3]), ("alt", [1, 3])]:
        actual = y[:, cols].sum(1)
        out[label] = compare(
            *[(p[k][:, cols].sum(1) - actual) ** 2 for k in ("base", "full")]
        )
    return out


def binary(d, label):
    hist, marker, x, y = d[:, :4].T
    u = m.inputs(x, hist, marker)
    other = "tel" if label == "alt" else "alt"
    target = m.encode(y & 1 if label == "alt" else y >> 1, 2)
    base = label + " histology" + MARK
    errors = {
        k: m.brier(target, m.nested(m.design(u, f), target))
        for k, f in [
            ("own", label),
            ("both", label + " " + other),
            ("control", base),
            ("linked", base + " " + other),
        ]
    }
    return {
        "scores": {k: v.mean() for k, v in errors.items()},
        "other_assay": compare(errors["control"], errors["linked"]),
        "other_alone": compare(errors["own"], errors["both"]),
    }


def omit(d):
    results = {"base": [], "state": [], "interactions": []}
    for i in range(len(d)):
        _, _, e = forecast(np.delete(d, i, axis=0), short=True)
        for k, v in results.items():
            v.append(gain(e[k], e["expanded" if k == "interactions" else "full"]))
    return {k: [min(v), max(v)] for k, v in results.items()}


def shuffle(d, reps=999):
    h, k, x, y = d[:, :4].T
    target = m.encode(y, 4)
    rng = np.random.default_rng(5602)
    groups = [np.flatnonzero((h * 4 + x) == i) for i in np.unique(h * 4 + x)]
    groups = [g for g in groups if len(set(k[g])) > 1]

    def loss(v):
        z = m.design(m.inputs(x, h, v), FULL)
        return m.brier(target, m.nested(z, target)).mean()

    real = loss(k)
    draws = []
    for _ in range(reps):
        new = k.copy()
        for g in groups:
            new[g] = rng.permutation(k[g])
        draws.append(loss(new))
    return {
        "movable": sum(map(len, groups)),
        "strata": len(groups),
        "draws": reps,
        "as_good": int(sum(q <= real + 1e-12 for q in draws)),
        "errors": np.percentile(draws, [2.5, 50, 97.5]).tolist(),
    }


def transfer(d, counts):
    hist, k, x, y = d[:, :4].T
    out = {"complete": int(counts.sum())}
    base, extra = m.external(counts, k)
    for v, label in [(x, "entry"), (y, "second")]:
        target = m.encode(v, 4)
        local = m.nested(m.design(m.inputs(x, hist, k), "atrx promoter"), target)
        a, b, c = [m.brier(target, p) for p in [base, extra, local]]
        out[label] = {
            "scores": [a.mean(), b.mean(), c.mean()],
            "gain": compare(a, b),
            "vs_local": compare(c, b),
        }
    return out


def run(folder, download=False):
    if sha256((src.HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    pdf = src.verify(folder, download)
    chart = src.image(pdf, 11)
    d = src.longitudinal(chart)
    for delta in [-1, 1]:
        np.testing.assert_array_equal(src.longitudinal(chart, delta), d)
    initial = src.image(pdf, 5)
    out = {
        "plan": PLAN,
        "second": four(d),
        "last": four(d, 4),
        "pairs": four(d[d[:, 5] == 2]),
        "omit": omit(d),
        "shuffle": shuffle(d),
        "binary": {k: binary(d, k) for k in ["tel", "alt"]},
        "transfer": {
            name: transfer(d, src.diagnostic(initial, delta))
            for name, delta in [("center", 0), ("left", -0.5), ("right", 0.5)]
        },
    }
    main = out["second"]
    out["passed"] = bool(
        all(
            main["gains"][k][0] >= 2 and main["gains"][k][1] > 0
            for k in ["base", "state", "interactions"]
        )
        and min(
            main["tel"][0],
            main["alt"][0],
            out["last"]["gains"]["base"][0],
            out["pairs"]["gains"]["base"][0],
        )
        > 0
        and out["shuffle"]["movable"] >= 20
        and out["shuffle"]["as_good"] < 25
    )
    return out


def dump(o):
    def fmt(x):
        if isinstance(x, dict):
            return {k: fmt(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fmt(v) for v in x]
        return round(float(x), 9) if isinstance(x, float) else x

    return json.dumps(fmt(o), sort_keys=True, indent=2, allow_nan=False) + "\n"
