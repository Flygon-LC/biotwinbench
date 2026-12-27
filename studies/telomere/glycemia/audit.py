"""Investigate assignment, timing, assay error and within-population generalization."""

import argparse
import json
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_metabolism import fit

from .perturb import FILES, HERE, TIME, clean, curves, donors, table, turnover, verify

PLAN = "07b8df6a02cae28c73baff063ba01b095513c14a4ca623578e14d1854fc344d2"


def independent(folder, groups):
    rows = table(folder / "donation.xlsx")
    out = {}
    for name, start, stop, heading in [
        ("With", 3, 235, "Donors with type 2 diabetes"),
        ("Without", 235, len(rows), "Donors without diabetes"),
    ]:
        if rows[start][0] != heading:
            raise ValueError("Sheet changed")
        raw = [
            r for r in rows[start + 1 : stop] if r[0] in {f"Week {j}" for j in range(9)}
        ]
        x, y, signals = groups[name]
        if [r[0] for r in raw] != [f"Week {j}" for j in range(9)] * len(y):
            raise ValueError("Out of order")
        a = np.array([r[2:12] for r in raw], object).reshape(len(y), 9, -1)
        d = a[:, :, :6].astype(float).reshape(len(y), 9, 3, 2)
        mean = np.divide(np.nansum(d, axis=3), np.maximum(1, np.isfinite(d).sum(3)))
        mean[~np.isfinite(d).any(3)] = np.nan
        checks = np.log(mean[:, 1:]) - np.log(mean[:, 0, None, :])
        np.testing.assert_allclose(checks, signals[:, :, :3], atol=1e-12)
        np.testing.assert_allclose(
            np.log(a[:, 1:, 6].astype(float) / a[:, 0, 6, None].astype(float)),
            signals[:, :, 3],
        )
        np.testing.assert_allclose(np.mean(checks, axis=2), y, atol=1e-12)
        np.testing.assert_allclose(
            x,
            np.c_[
                np.log(mean[:, 0]).mean(1),
                np.log(a[:, 0, 9].astype(float)),
                a[:, 0, 6].astype(float),
            ],
        )
        # Independent midpoint sum of influx, 24 samples per day.
        for rate in (78, 158):
            mass, sig = turnover(TIME, rate)
            for day, m, s in zip(TIME, mass, sig, strict=True):
                t = (np.arange(day * 24) + 0.5) / 24
                flow = 0.1 * np.log(5) / rate * 5 ** (-t / rate) / 24
                total = 0.9 + flow.sum()
                measured = (0.9 + flow @ (day - t) / 53) / total
                np.testing.assert_allclose(
                    [np.log(total), np.log(measured)], [m, s], rtol=0, atol=1e-8
                )
        out[name] = d
    return out


def mse(y, p):
    return np.nanmean((y - p) ** 2, axis=-1)


def gain(a, b):
    return 100 * (1 - a.mean() / b.mean())


def permutation(y, slow):
    """Exact subset sums. Each possible slow assignment gets one vote."""
    fast_cost = mse(y, turnover(TIME, 78)[1])
    delta = mse(y, turnover(TIME, 158)[1]) - fast_cost
    observed = delta[slow].sum()
    halves = np.array_split(delta, 2)

    def sums(x, n):
        return np.array([sum(v) for v in combinations(x, n)])

    num = den = 0
    for k in range(slow.sum() + 1):
        a = sums(halves[0], k)
        b = np.sort(sums(halves[1], slow.sum() - k))
        num += int(np.searchsorted(b, observed - a + 1e-14, side="right").sum())
        den += len(a) * len(b)
    return {"total": den, "as_good": num, "fraction": num / den}


def predictions(x, y):
    n = len(x)
    slow = x[:, 1] <= np.log(26)
    rates = turnover(TIME, np.arange(30, 201, 2)[:, None])[1]
    profiles = mse(y[:, None, :], rates[None, :, :])

    @cache
    def ridge(excluded, quad):
        # All predictions for the removed donors share a training design.
        train = np.ones(n, dtype=bool)
        train[list(excluded)] = False
        a = x[train]
        b = y[train]
        out = []
        for col in b.T:
            valid = np.isfinite(col)
            out.append(fit(a[valid], col[valid], (0, 1, 2), quad).project(x))
        return np.stack(out, axis=1)

    def one(i, removed):
        outer = tuple(sorted((i, *removed)))
        ids = [k for k in range(n) if k not in outer]
        match = [k for k in ids if slow[k] == slow[i]]
        if not match:
            raise ValueError("Empty group")
        out = {
            "profile": np.nanmean(y[ids], 0),
            "threshold": np.nanmean(y[match], 0),
            "common_rate": rates[profiles[ids].sum(0).argmin()],
        }
        target = y[match]
        for k, v in [
            ("offset", np.ones(8)),
            ("slope", TIME),
            ("saturation", -np.expm1(-TIME / 30)),
        ]:
            out[k] = v * np.nansum(v * target) / np.sum(np.isfinite(target) * v**2)

        def regression(j):
            tr = [k for k in ids if np.isfinite(y[k, j])]
            mu = x[tr, 1].mean()
            avg = y[tr, j].mean()
            z = x[tr, 1] - mu
            return avg + (x[i, 1] - mu) * (z @ (y[tr, j] - avg)) / (z @ z)

        out["log_ferritin"] = np.array([regression(j) for j in range(8)])
        for quad, key in [(False, "linear"), (True, "quadratic")]:
            inner = np.stack([ridge(tuple(sorted((*outer, r))), quad)[r] for r in ids])
            scores = np.nanmean((inner - y[ids, :, None]) ** 2, 1).mean(0)
            values = ridge(outer, quad)[i]
            out[key] = values[:, 3]
            out[key + "_tuned"] = values[:, scores.argmin()]
        return out

    def leave(removed):
        people = [one(i, removed) for i in range(n) if i not in removed]
        return {k: np.stack([v[k] for v in people]) for k in people[0]}

    return leave


def contrast(y, pred):
    loss = {k: mse(y, a) for k, a in pred.items()}
    n = len(y)
    weights = np.random.default_rng(344).multinomial(n, np.full(n, 1 / n), 10000)
    a = loss["fixed"]

    def diff(b):
        return {
            "gain": gain(a, b),
            "interval": np.quantile(
                100 * (1 - (weights @ a) / (weights @ b)), [0.025, 0.975]
            ).tolist(),
        }

    return {k: diff(b) for k, b in loss.items() if k != "fixed"}


def simple(x):
    ref = curves(x, 1)
    ref["retain"] = np.zeros_like(ref["fixed"])
    return ref


def review(x, y, observed, d):
    slow = x[:, 1] <= np.log(26)
    phys = simple(x)
    fixed = phys["fixed"]
    leave = predictions(x, y)
    pred = (
        phys
        | leave(())
        | {
            "constant": np.broadcast_to(fixed.mean(1, keepdims=True), y.shape),
            "reverse_time": fixed[:, ::-1],
            "supplement": turnover(TIME, np.where(slow, 32, 31)[:, None])[1],
        }
    )
    raw = contrast(y, pred)
    deletions = []
    for j in range(len(y)):
        use = np.arange(len(y)) != j
        costs = mse(y[use], fixed[use])
        deletions.append(
            {k: gain(costs, mse(y[use], v)) for k, v in leave((j,)).items()}
        )
    for k in deletions[0]:
        vals = [g[k] for g in deletions]
        raw[k]["deletion"] = [min(vals), max(vals)]

    def center(a):
        return a - np.nanmean(np.where(np.isfinite(y), a, np.nan), 1, keepdims=True)

    def diff(a):
        return np.diff(a, axis=1, prepend=0.0)

    tests = {
        "raw": raw,
        "within_person": contrast(center(y), {k: center(v) for k, v in pred.items()}),
        "adjacent": contrast(diff(y), {k: diff(v) for k, v in pred.items()}),
        "assignment": {
            k: permutation(v, slow)
            for k, v in [
                ("combined", y),
                ("Premier", observed[:, :, 0]),
                ("Tosoh", observed[:, :, 1]),
                ("Roche", observed[:, :, 2]),
            ]
        },
    }
    valid = np.isfinite(y).all(1)
    tests["complete"] = {
        "n": int(valid.sum()),
        "values": contrast(y[valid], simple(x[valid])),
    }
    for k in range(2):
        raw = d[:, :, :, k]
        ratios = np.log(raw[:, 1:] / raw[:, 0, None, :])
        vals = np.mean(ratios, 2)
        keep = np.isfinite(vals).any(1)
        tests["replicate" + str(k + 1)] = {
            "n": int(keep.sum()),
            "values": contrast(vals[keep], simple(x[keep])),
        }
    first = (
        np.mean(np.where(np.isfinite(d[:, 0]), d[:, 0], 0), 2)
        * 2
        / np.maximum(1, np.isfinite(d[:, 0]).sum(2))
    )
    cross = []
    for j in range(3):
        other = np.delete(first, j, axis=1).mean(1)
        signal = observed[:, :, j] + np.log(first[:, j] / other)[:, None]
        cross.append(contrast(signal, phys))
    tests["cross_assay"] = cross
    grid = []
    for l in [80, 90, 100, 106, 110, 120, 130]:
        for amount in [0.08, 0.1, 0.12]:
            slow_curve = turnover(TIME, 158, l, amount)[1]
            fast_curve = turnover(TIME, 78, l, amount)[1]
            for limit in range(15, 41):
                p = np.where(x[:, 1, None] <= np.log(limit), slow_curve, fast_curve)
                loss = mse(y, p)
                grid.append(
                    [
                        limit,
                        l,
                        amount,
                        gain(loss, mse(y, 0)),
                        gain(loss, mse(y, fast_curve)),
                        gain(loss, mse(y, slow_curve)),
                        gain(loss, mse(y, pred["profile"])),
                    ]
                )
    tests["grid"] = grid
    return tests


def run(folder, download=False):
    if sha256((HERE / "DONOR_AUDIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    folder = verify(folder, download, {"donation.xlsx": FILES["donation.xlsx"]})
    g = donors(folder)
    blocks = independent(folder, g)
    x, y, _ = (np.concatenate(v) for v in zip(*g.values(), strict=True))
    return {
        "plan": PLAN,
        "pooled": contrast(y, simple(x)),
        "groups": {k: review(*values, blocks[k]) for k, values in g.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "audit.json"
    text = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("Donor comparison changed")
        print("Donor replay matches.")
    else:
        path.write_text(text)
