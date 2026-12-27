"""Both readings face exactly the same future counts and donor splits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .pair import extend
from .portability import HERE, clean, gain, observations
from .sources import verify

PLAN = "ac5399b63a9278701b0af92532439ec8573ed67bcfc3003ac815881a0cce6bf8"


def base_estimate(features, train, name, y):
    if name == "age":
        return -0.2 * features[:, 0]
    center = features[train].mean(0)
    sd = features[train].std(0)
    z = (features - center) / np.where(sd > 0, sd, 1)
    a = z[train]
    offset = y[train].mean()
    return offset + z @ np.linalg.solve(
        a.T @ a + 0.1 * len(a) * np.eye(a.shape[1]), a.T @ (y[train] - offset)
    )


def batch_extend(x, train, query, y):
    """Exact lower/upper neighbor predictions for many 1-D isotonic regressions.

    At sorted position k take max over valid starts <= k of the minimum
    interval mean over valid ends >= k. Split only between distinct values.
    """
    xs = x[:, train]
    order = np.argsort(xs, axis=1)
    s = np.take_along_axis(xs, order, axis=1)
    sums = np.cumsum(y[order], axis=1)
    before = np.column_stack((np.zeros(len(x)), sums[:, :-1]))
    m = s.shape[1]
    row = np.arange(m)
    span = row[None, :] - row[:, None] + 1
    avg = (sums[:, None, :] - before[:, :, None]) / np.maximum(span, 1)
    starts = np.column_stack((np.ones(len(x), bool), np.diff(s) > 0))
    ends = np.column_stack((np.diff(s) > 0, np.ones(len(x), bool)))
    valid = starts[:, :, None] & ends[:, None, :] & (span > 0)
    low = np.minimum.accumulate(np.where(valid, avg, np.inf)[:, :, ::-1], axis=2)[
        :, :, ::-1
    ]
    out = []
    for idx in query:
        q = x[:, idx, None]
        left = np.maximum((s <= q).sum(1) - 1, 0)
        right = np.minimum((s < q).sum(1), m - 1)

        def step(k):
            return np.where(
                starts & (row <= k[:, None]), low[np.arange(len(x)), :, k], -np.inf
            ).max(1)

        out.append((step(left) + step(right)) / 2)
    return np.column_stack(out)


def assess(u, v, y, name):
    age, d, pd, _, _ = v
    speed = (pd - u[2]) / (d - u[1])
    base = np.column_stack((age, d, pd, speed))
    curves = {"reference": []}
    n = len(age)
    ix = np.triu_indices(n, 1)
    for a, b in zip(*ix, strict=True):
        q = [a, b]
        train = ~np.isin(np.arange(n), q)
        r = y - base_estimate(base, train, name, y)
        e = r[a] - r[b]
        curves["reference"].append(e)
        for label, src in (("early", u), ("later", v)):
            for k, cols in (("activity", [4]), ("length", [3]), ("both", [3, 4])):
                x = src[cols].T
                step = extend(x[train], r[train], x[q])
                curves.setdefault(label + "_" + k, []).append(e - step[0] + step[1])
    return {k: np.square(a) for k, a in curves.items()}


def mismatch(u, v, y, name, loss):
    age, d, pd, _, _ = v
    base = np.column_stack((age, d, pd, (pd - u[2]) / (d - u[1])))
    n = len(y)
    early = u[4]
    later = v[4]
    # A swap and its complement exchange the two scores.
    masks = (np.arange(1 << n)[:, None] & (1 << np.arange(n))) != 0
    rng = np.random.default_rng(5521)
    perms = np.array([rng.permutation(n) for i in range(999)])
    fields = np.vstack((np.where(masks, later, early), early[perms], later[perms]))
    scores = np.zeros(len(fields))
    i, j = np.triu_indices(n, 1)
    for a, b in zip(i, j, strict=True):
        train = ~np.isin(np.arange(n), [a, b])
        r = y - base_estimate(base, train, name, y)
        f = batch_extend(fields, train, [a, b], r[train])
        scores += (r[a] - r[b] - f[:, 0] + f[:, 1]) ** 2
    scores /= len(i)
    swaps = scores[: len(masks)]
    if not np.allclose(
        swaps[[0, -1]],
        [loss["early_activity"].mean(), loss["later_activity"].mean()],
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError("isotonic algorithms disagree")
    delta = swaps[::-1] - swaps
    return {
        "swap_count": len(masks),
        "at_least_as_early_favorable": int(np.sum(delta >= delta[0] - 1e-10)),
        "permutations": 999,
        "wrong_donor_at_least_as_good": {
            k: int(np.sum(s <= loss[k + "_activity"].mean() + 1e-10))
            for k, s in zip(
                ("early", "later"), np.split(scores[len(masks) :], 2), strict=True
            )
        },
    }


def study(u, v, y, name):
    loss = assess(u, v, y, name)
    n = len(y)
    counts = np.random.default_rng(88263).multinomial(n, np.full(n, 1 / n), size=10000)
    i, j = np.triu_indices(n, 1)
    weights = counts[:, i] * counts[:, j]
    out = {
        "mse": loss["reference"].mean(),
        "specificity": mismatch(u, v, y, name, loss),
    }
    for k, a in loss.items():
        if k == "reference":
            continue
        ref = loss["reference"]
        out[k] = {
            "mse": a.mean(),
            "gain": gain(ref.mean(), a.mean()),
            "interval": np.percentile(gain(weights @ ref, weights @ a), [2.5, 97.5]),
        }
    refits = []
    for k in range(n):
        keep = np.arange(n) != k
        refits.append(assess(u[:, keep], v[:, keep], y[keep], name))
    for k in ["early_activity", "later_activity"]:
        g = [gain(r["reference"].mean(), r[k].mean()) for r in refits]
        out[k]["refit_omit_range"] = np.percentile(g, [0, 100])
    return out


def run(cache):
    if sha256((HERE / "TIMING.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    root = verify(cache)
    first = observations(root, "P1")
    third = observations(root, "P3")
    if not np.all(first[0] == third[0]) or not np.all(third[1] > first[1]):
        raise ValueError("prefix")
    return clean(
        {
            "plan": PLAN,
            **{
                k: study(first[:-1], third[:-1], third[-1], k)
                for k in ("age", "growth")
            },
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run(args.cache)
    if args.check:
        if data != json.loads((HERE / "timing.json").read_text()):
            raise ValueError("timing results differ")
        print(
            "Assay timing, refits, all 16,384 swaps and 999 donor permutations reproduced."
        )
    else:
        print(json.dumps(data, allow_nan=False, indent=2))
