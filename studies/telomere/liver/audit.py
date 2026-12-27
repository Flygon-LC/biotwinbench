"""Fit held-out predictions again in arbitrary index order via least squares."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from .host import HERE, read


def unordered(t, y, plate=None):
    triples = []
    for i, j in combinations(range(len(t)), 2):
        if (plate is not None and plate[i] != plate[j]) or t[i] == t[j]:
            continue
        early = i if t[i] < t[j] else j
        if t[early] <= 60 and y[early] == 1:
            triples.append((i, j, int(i == early)))
    return np.asarray(triples).T


def direct(a, slope, across=False):
    i, j, y = unordered(a.time, a.status, None if across else a.batch)
    x = a.clinical
    u, v = a.tumor, a.nearby
    d = v[i] - v[j]
    groups = {}
    for z, (k, l) in enumerate(zip(i, j, strict=True)):
        groups.setdefault(tuple(sorted(set(a.batch[[k, l]]))), []).append(z)
    result = {}
    for keys, ix in groups.items():
        kept = ~np.isin(a.batch, keys)
        tr = kept[i] & kept[j]
        q = (a.ratio > a.ratio[kept].mean()).astype(float)
        rates = 1.746**q
        prior = rates[i] / (rates[i] + rates[j])
        flat = np.full(len(y), 0.5)
        for name, predictors, base in [
            ("clinical", x, flat),
            ("tumor", np.c_[x, u], flat),
            ("nearby", np.c_[x, v], flat),
            ("joint", np.c_[x, u, v], flat),
            ("product", np.c_[x, u, v, (u + np.log(2)) * (v + np.log(2))], flat),
            ("continuous", np.c_[x, np.log(a.ratio)], flat),
            ("binary", np.c_[x, q], flat),
            ("linked", x, prior),
            ("source", x, flat + slope * d),
        ]:
            design = predictors[i] - predictors[j]
            scale = (0.1 * tr.sum()) ** 0.5
            k = design.shape[1]
            beta = np.linalg.lstsq(
                np.vstack([design[tr], np.eye(k) * scale]),
                np.r_[y[tr] - base[tr], np.zeros(k)],
                rcond=None,
            )[0]
            result.setdefault(name, np.full(len(y), np.nan))[ix] = np.clip(
                base[ix] + design[ix] @ beta, 0, 1
            )
    return {
        k: [
            np.mean((y - p) ** 2),
            np.mean((abs(y - p) < 0.5 - 1e-10) + 0.5 * (abs(p - 0.5) <= 1e-10)),
        ]
        for k, p in result.items()
    }


def run(folder):
    a, _, rows = read(folder)
    i, j, y = unordered(rows[:, 0], rows[:, 1])
    d = np.log(rows[i, 2] / rows[j, 2])
    b = np.linalg.lstsq(
        np.r_[d, np.sqrt(0.1 * len(d))][:, None], np.r_[y - 0.5, 0], rcond=None
    )[0][0]
    main = json.loads((HERE / "results.json").read_text())
    host = json.loads((HERE / "host.json").read_text())
    np.testing.assert_allclose(b, host["slope"], rtol=0, atol=1e-7)
    a = a.select(a.time > 6)
    for across in [False, True]:
        v = direct(a, b, across)
        source = v.pop("source")
        if not across:
            np.testing.assert_allclose(
                source, list(host["scores"]["source"].values()), rtol=0, atol=1e-7
            )
        else:
            gain = 100 * (1 - source[0] / v["clinical"][0])
            np.testing.assert_allclose(
                gain, host["alt"]["all"]["source vs clinical"], rtol=0, atol=1e-7
            )
        scores = (main["sensitivity"]["all"] if across else main)["metrics"]
        for k, r in v.items():
            np.testing.assert_allclose(
                r, [scores[k]["error"], scores[k]["ordering"]], rtol=0, atol=1e-7
            )
    print("Unordered pairs and separate least-squares implementation agree.")


def audit_events(folder):
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    s = json.loads((HERE / "events.json").read_text())
    a, _, _ = read(folder)
    a = a.select(a.time > 6)
    risks = []
    for i in np.flatnonzero((a.status == 1) & (a.time <= 60)):
        group = np.where((a.batch == a.batch[i]) & (a.time >= a.time[i]))[0]
        if len(group) > 1:
            risks.append((i, group))
    if len(risks) != s["events"]:
        raise ValueError("Risk set count")
    rows = np.array([a.batch[i] for i, _ in risks])
    # Log-sum-exp indexed by event. Padded rows are excluded with -inf.
    mask = np.zeros((len(rows), len(a.time)), bool)
    for k, (_, g) in enumerate(risks):
        mask[k, g] = True
    center = np.array([i for i, _ in risks])
    for key in ["clinical", "nearby", "linked", "joint"]:
        x = a.clinical
        if key == "nearby":
            x = np.c_[x, a.nearby]
        if key == "joint":
            x = np.c_[x, a.tumor, a.nearby]
        z = x[None, :, :] - x[center, None, :]
        losses = []
        for group in np.unique(rows):
            offset = np.zeros(len(a.time))
            if key == "linked":
                offset = np.log(1.746) * (a.ratio > np.mean(a.ratio[a.batch != group]))
            d = np.where(mask, offset - offset[center, None], -np.inf)
            tr = rows != group

            def fun(beta, z=z, d=d, tr=tr):
                v = z[tr] @ beta + d[tr]
                ll = logsumexp(v, axis=1)
                p = softmax(v, axis=1)
                return ll.mean() + 0.05 * (beta @ beta), (p[:, :, None] * z[tr]).sum(
                    1
                ).mean(0) + 0.1 * beta

            result = minimize(
                fun,
                np.zeros(z.shape[-1]),
                jac=True,
                method="BFGS",
                options={"gtol": 1e-9},
            )
            if np.max(abs(result.jac)) > 1e-6:
                raise ValueError("Second solver failed")
            losses.extend(
                logsumexp(z[~tr] @ result.x + d[~tr], axis=1) - np.log(mask[~tr].sum(1))
            )
        np.testing.assert_allclose(
            np.mean(losses), s["main"]["event"][key], rtol=0, atol=1e-6
        )
    print("Separate optimizer agrees on event scores.")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
    audit_events(Path(sys.argv[1]))
