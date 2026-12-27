"""Independent checks via singular values, crossing swaps and cumulative-sum slopes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_oxidation as m

from . import evaluate, sources

LOCK = "39dbd7814b7d94ffd5eb270d716043bf847961c3560d374bfb3ec0f1d9250452"


def independent(p):
    # Separate matrix construction and fit. Never read the evaluation change in select().
    x = np.column_stack([p.context, p.start[:, :4]])
    markers = np.column_stack([p.oxidation, p.start[:, 4:]])
    y = p.change[:, 0]
    z = np.zeros((len(y), 2))
    output = {k: np.empty_like(y) for k in ("base", "joint", "markers")}

    def calculate(train, test, model):
        scaled = (markers - markers[train].mean(0)) / markers[train].std(0)
        o = scaled[:, :4].mean(1)
        g = scaled[:, 4:].mean(1)
        load = (o + g + o.clip(min=0) * g.clip(min=0)) / 2
        data = {
            "base": x,
            "joint": np.column_stack([x, load]),
            "markers": np.column_stack([x, markers]),
        }[model]
        v = (data - data[train].mean(0)) / data[train].std(0)
        center = y[train].mean()

        def coefs(v):
            u, s, vt = np.linalg.svd(v[train], full_matrices=False)
            return vt.T @ (
                (u.T @ (y[train] - center))[:, None]
                * s[:, None]
                / (s[:, None] ** 2 + len(train) * m.PENALTIES)
            )

        b = coefs(v)
        if model == "joint":
            keep = b[-1, :] > 0
            b[:-1, keep] = coefs(v[:, :-1])[:, keep]
            b[-1, keep] = 0
        return v[test] @ b + center, np.column_stack([o, g])[test]

    def select(train, test, model):
        g = m.split(p.blocks[train], 51028, 4)
        losses = []
        for j in range(4):
            hold = train[g == j]
            values, _ = calculate(train[g != j], hold, model)
            losses.append(((values - y[hold, None]) ** 2).sum(0))
        values, features = calculate(train, test, model)
        return values[:, np.sum(losses, axis=0).argmin()], features

    fold = m.split(p.blocks, 51027, 5)
    for j in range(5):
        train, test = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
        for name, estimates in output.items():
            estimates[test], z[test] = select(train, test, name)
    primary = evaluate.assemble(p, tuple(output))[0]
    for name, v in output.items():
        np.testing.assert_allclose(primary[name][:, 0], v, rtol=0, atol=1e-10)
    return z, y - output["base"]


def events(x):
    # Sort each pair crossing once, then update ranks using adjacent swaps.
    a, b = x.T
    i, j = np.triu_indices(len(a), 1)
    u, v = a[i] - a[j], b[i] - b[j]
    mask = np.sign(u) * np.sign(v) < 0
    q = u[mask] / (u[mask] - v[mask])
    idx = q.argsort()
    if np.any(np.diff(q[idx]) < 1e-13):
        raise ValueError("Crossings not separated")
    order = np.lexsort((b, a))
    pos = order.argsort()
    yield order.copy()
    for left, right in zip(i[mask][idx], j[mask][idx], strict=True):
        lo, r = pos[left], pos[right]
        if abs(lo - r) != 1:
            raise ValueError("Nonadjacent crossing")
        pos[left], pos[right] = r, lo
        order[lo], order[r] = right, left
        yield order.copy()
    np.testing.assert_array_equal(order, np.lexsort((a, b)))


def hull(y, k):
    """Successive maximal prefix averages trace the least concave majorant."""
    nr, n = y.shape
    if not 1 <= k <= n // 2:
        raise ValueError("Invalid extreme group size")
    ends = np.r_[np.arange(k, n - k + 1), n]
    cum = np.cumsum(y, axis=1)[:, ends - 1]
    score = np.zeros(nr)
    rows = np.arange(nr)
    start = np.zeros(nr, dtype=int)
    base = np.zeros(nr)
    while len(rows):
        length = ends[None, :] - start[:, None]
        slope = np.full(length.shape, -np.inf)
        np.divide(cum[rows] - base[:, None], length, out=slope, where=length > 0)
        j = np.argmax(slope, axis=1)
        stop = ends[j]
        h = cum[rows, j]
        score[rows] += (h - base) ** 2 / (stop - start)
        remain = stop < n
        rows, start, base = rows[remain], stop[remain], h[remain]
    return 100 * score / (y * y).sum(1)


def maxima(x, y):
    from itertools import islice

    sizes = [1, *[int(np.ceil(p * len(y))) for p in (0.01, 0.05, 0.1)]]
    top = np.zeros(len(sizes))
    count = 0
    orders = iter(events(x))
    while batch := tuple(islice(orders, 512)):
        values = y[np.array(batch)]
        count += len(batch)
        top = np.maximum(top, [hull(values, k).max() for k in sizes])
    return {
        "orders": count,
        "gains": {str(k): v for k, v in zip(sizes, top, strict=True)},
    }


def run(p):
    if sha256((sources.HERE / "INFLUENCE.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed plan")
    first = json.loads((sources.HERE / "ceiling.json").read_text())
    z, y = independent(p)
    result = {"plan": LOCK}
    for key, c in (("add", 0), ("interaction", 0.5)):
        x = np.round(
            (z[:, ::-1] + c * np.prod(np.clip(z, 0, None), axis=1)[:, None]) * 1e6
        ).astype(np.int64)
        out = maxima(x, y)
        if (
            out["orders"] != first[key]["orders"]
            or abs(out["gains"]["1"] - first[key]["best"]) > 1e-8
        ):
            raise ValueError("Independent ceiling mismatch")
        result[key] = out
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    evaluate.save(
        run(sources.load(args.cache)[0]), sources.HERE / "audit.json", args.save
    )
