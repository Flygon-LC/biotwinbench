"""Check the exact correspondence of whole labels and dependence on participants."""

from dataclasses import replace
from hashlib import sha256
from itertools import permutations

import numpy as np

from .scale import HERE, advantage, loss, m, panel, predict, read, target

PLAN = "bd8a2f5a8d3c9225c7495fa1a2044656e7d036fc35287e6b45c6254ae8fe3c8a"


def mappings(a, b, z, mag, shared, options):
    # Train without seeing the test labels or their outcome associations.
    u, v = a.designs(z, True), b.designs(z, True)
    w, t = a.weights(), b.weights()
    y = target(a, mag)
    baseline = predict(a, b, z, mag, names=["history"])
    base = t @ loss(b, mag, baseline)["history"]
    x, ind = v["identity"]
    stacked = (
        np.tile(x, (len(shared) + 1, 1)),
        np.vstack([ind] + [np.tile(np.eye(len(z))[k], (len(x), 1)) for k in shared]),
    )
    vals, _ = m.predict(u["identity"], stacked, y, a.person, w)
    errors = (vals.reshape(-1, len(t)) - target(b, mag)) ** 2
    values = errors[1:] @ ((shared[None, :] == b.group[:, None]) * t[:, None])
    common = np.isin(b.group, shared)
    constant = (t * ~common) @ errors[0]
    costs = constant + values[options, np.arange(len(shared))].sum(1)
    # Cross-check every assignment by changing the test one-hot columns directly.
    d = np.broadcast_to(b.group, (len(options), len(t))).copy()
    d[:, common] = shared[options[:, np.searchsorted(shared, b.group[common])]]
    direct = []
    for part in np.array_split(d, 24):
        vv = (np.tile(x, (len(part), 1)), np.eye(len(z))[part.ravel()])
        fit = m.predict(u["identity"], vv, y, a.person, w)[0].reshape(-1, len(t))
        direct.extend((fit - target(b, mag)) ** 2 @ t)
    np.testing.assert_allclose(costs, direct, rtol=1e-8, atol=1e-10)
    return 100 * (1 - costs / base)


def describe(score, perms):
    fixed = []
    for j in range(perms.shape[1]):
        v = score[perms[:, j] == j]
        fixed.append((int((v >= score[0] - 1e-8).sum()), float(v.min())))
    return {
        "actual": float(score[0]),
        "n": len(score),
        "as_good": int((score >= score[0] - 1e-8).sum()),
        "min": float(score.min()),
        "max": float(score.max()),
        "one_lock": list(max(fixed)),
        "locks_positive": sum(low > 0 for _, low in fixed),
    }


def subset(q, mask):
    return replace(
        q,
        person=np.unique(q.person[mask], return_inverse=True)[1],
        group=q.group[mask],
        times=q.times[mask],
        values=q.values[mask],
        others=q.others[mask],
    )


def split(q):
    return (np.random.default_rng(6001).permutation(q.size) % 5)[q.person]


def refit(a, b, z, mag, folds, counts=None):
    u, v = a.designs(z, True), b.designs(z, True)
    y = target(a, mag)
    w = a.weights(counts)
    out = {
        k: m.predict(u[k], v[k], y, a.person, w, fixed=folds)[0]
        for k in ("history", "identity")
    }
    return loss(b, mag, out)


def deletions(a, b, z, mag):
    gains = []
    for j in range(a.size + 1):
        e = refit(a, b, z, mag, split(a), np.arange(a.size) != j)
        costs = np.array(
            [np.bincount(b.person, b.weights() * e[k]) for k in ("history", "identity")]
        )
        denom, num = costs.sum(1, keepdims=True) - np.pad(costs, ((0, 0), (0, 1)))
        gains.append(100 * (1 - num / denom))
    return np.stack(gains)


def influences(u, v):
    average = (u + v) / 2
    return {
        "n": int(u.size),
        "mean_min": float(average.min()),
        "mean_max": float(average.max()),
        "lose_average": int((average < 0).sum()),
        "lose_both": int(((u < 0) & (v < 0)).sum()),
    }


def test_subset(a, b, z, mag, ma, mb):
    a1, b1 = subset(a, ma), subset(b, mb)
    return [
        advantage(refit(q, r, z, mag, f), r.weights())
        for q, r, f in [(a1, b1, split(a)[ma]), (b1, a1, split(b)[mb])]
    ]


def build(folder, download=False):
    if sha256((HERE / "ALIGN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    keys, z, people = read(folder, download)
    a, b = [panel(r, keys) for r in people]
    shared = np.intersect1d(a.group, b.group)
    if len(shared) != 6:
        raise ValueError("Expected six shared groups")
    options = np.array(list(permutations(range(len(shared)))))
    result = {"plan": PLAN}
    for mag, name in enumerate(["change", "magnitude"]):
        left = mappings(a, b, z, mag, shared, options)
        right = mappings(b, a, z, mag, shared, np.argsort(options, axis=1))
        u, v = deletions(a, b, z, mag), deletions(b, a, z, mag).T
        np.testing.assert_allclose(
            [u[-1, -1], v[-1, -1]], [left[0], right[0]], atol=1e-8
        )
        i, j = np.unravel_index(np.argmin((u + v)[:-1, :-1]), (a.size, b.size))
        check = test_subset(a, b, z, mag, a.person != i, b.person != j)
        np.testing.assert_allclose(check, [u[i, j], v[i, j]], atol=1e-7)
        omitted = np.array(
            [test_subset(a, b, z, mag, a.group != k, b.group != k) for k in shared]
        )
        result[name] = {
            "us": describe(left, options),
            "italy": describe(right, options),
            "joint": describe((left + right) / 2, options),
            "single": influences(
                np.r_[u[-1, :-1], u[:-1, -1]], np.r_[v[-1, :-1], v[:-1, -1]]
            ),
            "double": influences(u[:-1, :-1], v[:-1, :-1]),
            "worst_double": check,
            "omit_label": {
                "minimum": omitted.min(0).tolist(),
                "maximum": omitted.max(0).tolist(),
                "both_negative": int((omitted.max(1) < 0).sum()),
            },
        }
    return result
