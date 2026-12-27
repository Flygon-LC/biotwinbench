"""Third visit in Swedish twins with family-held-out fits."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

from studies.telomere.landmark.order import summary


def fetch(cache, download):
    if (
        sha256(Path(__file__).with_name("RETURN.md").read_bytes()).hexdigest()
        != "dc2161237224931a04518979d04a656be5f192221a7917999dc06e90985bf9df"
    ):
        raise ValueError("plan changed")
    f = cache / "elife-51507-supp2.xlsx"
    if f.exists():
        raw = f.read_bytes()
    elif download:
        with urlopen(
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC7012595.1/" + f.name,
            timeout=60,
        ) as r:
            raw = r.read()
    else:
        raise FileNotFoundError(f)
    if (
        sha256(raw).hexdigest()
        != "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269"
    ):
        raise ValueError("workbook digest")
    if not f.exists():
        f.write_bytes(raw)
    wb = load_workbook(f, read_only=True, data_only=True)
    try:
        wb.active.reset_dimensions()
        it = wb.active.iter_rows(max_col=15, values_only=True)
        if next(it)[-4:] != ("physio_age", "cognition", "fai", "fi"):
            raise ValueError("unexpected panel")
        people = {}
        for _, pid, fam, wave, sex, age, ts, *fields in it:
            if ts is not None:
                people.setdefault((fam, pid), []).append(
                    [age, wave, {"men": 0, "women": 1}[sex], ts, *fields[-4:]]
                )
        keys = sorted(k for k in people if len(people[k]) >= 3)
        visits = np.array([sorted(people[k])[:3] for k in keys], float)
    finally:
        wb.close()
    if (
        len(keys) != 303
        or (np.diff(visits[:, :, :2], axis=1) <= 0).any()
        or (visits[:, :, 3] <= 0).any()
    ):
        raise ValueError("unexpected coverage")
    return np.array([k[0] for k in keys]), visits


def design(v):
    a, b = v[:, :2, 3].T
    age = v[:, 1, 0]
    own = np.c_[v[:, 1, 2], age, age**2, np.diff(v[:, :, 0], axis=1), v[:, :, 1], b, a]
    return {
        "latest": own[:, :-1],
        "history": own,
        "linked": np.c_[own, v[:, :2, 4:].reshape(len(a), -1)],
        "quadratic": np.c_[own, a * a, b * b, a * b, age * a, age * b],
        "current": np.c_[own, v[:, 1, 4:]],
    }


def folds(family, k, seed):
    u, idx = np.unique(family, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(u)) % k)[idx]


def fit(x, y, grid):
    avg = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-12] = 1.0
    a = (x - avg) / sd
    w = (
        np.linalg.solve(
            a.T @ a / len(y) + np.array(grid)[:, None, None] * np.eye(x.shape[1]),
            (a.T @ (y - y.mean()) / len(y))[None, :, None],
        )[:, :, 0]
        / sd
    )
    return w.T, y.mean() - w @ avg


def tuned(x, y, labels):
    grid = 10.0 ** np.arange(-3, 3)
    losses = np.zeros(len(grid))
    for f in np.unique(labels):
        t = labels != f
        w, b = fit(x[t], y[t], grid)
        losses += np.sum((x[~t] @ w + b - y[~t, None]) ** 2, axis=0)
    return fit(x, y, [grid[np.argmin(losses)]])


def predict(v, family, seed, check=False):
    y = v[:, 2, 3]
    inputs = design(v)
    labels = folds(family, 5, seed)
    result = {k: np.zeros(len(v)) for k in inputs}
    swapped = np.zeros((500, len(v)))
    moved = 0
    for f in range(5):
        train = labels != f
        inner = folds(family[train], 4, seed + 117 + f)
        for name, x in inputs.items():
            w, b = tuned(x[train], y[train], inner)
            result[name][~train] = (x[~train] @ w + b)[:, 0]
            if check and name == "linked":
                rng = np.random.default_rng(seed + 701 + f)
                block = v[~train, 1, 2] * 100 + np.floor(v[~train, 1, 0] / 10)
                scores = x[~train, -8:] @ w[-8:, 0]
                perm = np.tile(scores, (500, 1))
                for value in np.unique(block):
                    inds = np.flatnonzero(block == value)
                    perm[:, inds] = rng.permuted(perm[:, inds], axis=1)
                    moved += int((perm[:, inds] != scores[inds]).sum())
                swapped[:, ~train] = result[name][~train] + (perm - scores)
    return (
        {k: (a - y) ** 2 for k, a in result.items()},
        ((swapped - y) ** 2).mean(1),
        moved / (500 * len(v)),
    )


def boot(family, errors, model):
    u, idx = np.unique(family, return_inverse=True)
    weights = np.random.default_rng(4316).multinomial(
        len(u), np.ones(len(u)) / len(u), size=10000
    )

    def loss(k):
        return weights @ np.bincount(idx, weights=errors[k])

    return {
        k: [
            100 * (1 - errors[model].mean() / e.mean()),
            *np.percentile(100 * (1 - loss(model) / loss(k)), [2.5, 97.5]),
        ]
        for k, e in errors.items()
        if k != model
    }


def compact(o):
    if isinstance(o, dict):
        return {k: compact(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [compact(i) for i in o]
    return round(float(o), 8) if isinstance(o, (float, np.floating)) else int(o)


def study(cache, download=False):
    family, v = fetch(cache, download)
    v[:, :, 3] = np.log(v[:, :, 3])
    x, y, z = v[:, :, 3].T
    gaps = np.diff(v[:, :, 0], axis=1)
    preds = {
        "repeat": y,
        "continue": y + (y - x) * gaps[:, 1] / gaps[:, 0],
        "stable": (x + y) / 2,
    }
    raw = {k: (p - z) ** 2 for k, p in preds.items()}
    out = {
        "n": len(v),
        "families": len(np.unique(family)),
        "bounds": summary(y, z, len(v)),
        "actual_drops": np.sum(z < y),
        "mse": {k: e.mean() for k, e in raw.items()},
        "stable": boot(family, raw, "stable"),
    }
    keep = np.isfinite(v[:, :2, 4:]).all((1, 2))
    v = v[keep]
    family = family[keep]
    if len(v) != 193:
        raise ValueError("coverage")
    results, swap, moved = predict(v, family, 4300, True)
    values = [results] + [predict(v, family, s)[0] for s in range(4301, 4310)]
    out["panel"] = {
        "n": len(v),
        "families": len(np.unique(family)),
        "mse": {k: e.mean() for k, e in results.items()},
        "linked": boot(family, results, "linked"),
        "split_gains": [
            100 * (1 - r["linked"].mean() / r["history"].mean()) for r in values
        ],
        "swaps_at_least_as_good": np.sum(swap <= results["linked"].mean()),
        "fraction_moved": moved,
    }
    return compact(out)
