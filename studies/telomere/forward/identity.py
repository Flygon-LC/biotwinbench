"""Paired comparisons at the same visits. Leave both siblings out as a unit."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evaluate import ci, gain
from .sources import build, visit_rows

LABELS = ["telomere", "physiological", "cognition", "functional", "frailty"]


def aligned(data, k=3, excluded=()):
    differences = []
    for g, group in sorted(data.items()):
        if len(group) != 2 or g in excluded:
            continue
        x, y = [v[np.isfinite(v[:, k])] for v in group.values()]
        if not len(x) or not len(y) or round(abs(x[0, 0] - y[0, 0]), 3) > 1:
            continue
        start = max(x[0, 0], y[0, 0])
        a, b = [v[np.round(v[:, 0] - start, 3) >= 5] for v in (x, y)]
        if not len(a) or not len(b) or round(abs(a[0, 0] - b[0, 0]), 3) > 1:
            continue
        u, v = np.stack([x[0, 3:], a[0, 3:]]), np.stack([y[0, 3:], b[0, 3:]])
        u[:, 0] = np.log(u[:, 0])
        v[:, 0] = np.log(v[:, 0])
        differences.append(u - v)
    return np.array(differences)


def scores(x):
    return (1 + np.sign(x[:, 0]) * np.sign(x[:, 1])) / 2


def cross(x, y):
    err = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        b = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
        err.append((x[i] @ b - y[i]) ** 2)
    return np.array(err)


def ratio(a, b, ids):
    return ci(gain(a.mean(), b.mean()), gain(a[ids].mean(1), b[ids].mean(1)))


def summarize(x, rng):
    n = len(x)
    ids = rng.integers(n, size=(10000, n))
    rank = scores(x)
    loss = cross(x[:, :1], x[:, 1])
    return {
        "n": n,
        "correct": int((rank == 1).sum()),
        "ties": int((rank == 0.5).sum()),
        "accuracy": ci(rank.mean(), rank[ids].mean(1)),
        "gain_vs_tie": ratio(loss, x[:, 1] ** 2, ids),
    }


def matched(v, k, rng):
    x = v[:, :, 0]
    y = v[:, :, k]
    results = summarize(y, rng)
    ids = rng.integers(len(x), size=(10000, len(x)))
    s = scores(x)
    d = scores(y) - s
    results["same_people_telomere"] = float(s.mean())
    results["accuracy_difference"] = ci(d.mean(), d[ids].mean(1))
    joint = v[:, 0, [0, k]]
    results["predict_telomere"] = ratio(
        cross(joint, x[:, 1]), cross(x[:, :1], x[:, 1]), ids
    )
    results["predict_function"] = ratio(
        cross(joint, y[:, 1]), cross(y[:, :1], y[:, 1]), ids
    )
    return results


def run(folder):
    if (
        sha256(Path(__file__).with_name("IDENTITY.md").read_bytes()).hexdigest()
        != "ab88fd05246f6b28e42022b2f1d377349a4209b3cbe8bbde3a2d9c04126b24c5"
    ):
        raise ValueError("identity plan changed")
    data = visit_rows(folder)
    exclude = set(build(data).family)
    v = aligned(data)
    if len(v) != 62:
        raise ValueError("paired coverage changed")
    rng = np.random.default_rng(756)
    allfive = v[np.isfinite(v).all((1, 2))]
    out = {
        "telomere": summarize(v[:, :, 0], rng),
        "matched": {},
        "all_complete": len(allfive),
        "other_families": {},
    }
    if len(allfive) >= 20:
        out["same_five"] = {
            name: summarize(allfive[:, :, k], rng) for k, name in enumerate(LABELS)
        }
    for k, name in enumerate(LABELS[1:], 1):
        paired = v[np.isfinite(v[:, :, k]).all(1)]
        out["matched"][name] = matched(paired, k, rng)
        z = aligned(data, 3 + k, exclude)
        out["other_families"][name] = summarize(z[:, :, k], rng)
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
