"""Matched differences by donor and tissue inside each lab container."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_regions import SITES, RegionalSignal
from biotwinbench.simulators.tissue_telomeres import features
from studies.telomere.tissues.evaluate import clean
from studies.telomere.tissues.sources import LABELS, load, verify
from studies.telomere.tissues.transfer import EXTERNAL
from studies.telomere.tracking.batch import FILE, FILES
from studies.telomere.tracking.batch import load as read_fgds

from .evaluate import HERE
from .reserve import RESERVED, calibrate, restrict

PLAN = "26414afcda58a6f040c70925786ee01da1e567a9d7b894637ddb6ae26545f2ad"
NAMES = ("demographic", "transfer", "pooled", "by_pair", "ridge_base", "ridge_joint")


@dataclass
class Row:
    donors: tuple
    groups: tuple
    sites: tuple
    z: np.ndarray
    observed: np.ndarray
    residual: np.ndarray
    baseline: np.ndarray | None = None


def records(ds, cal, more, strict=False):
    rows = []
    for (i, a), (j, b) in combinations(enumerate(ds), 2):
        if strict and (a.decade, a.sex) != (b.decade, b.sex):
            continue
        u, v = a.readings, b.readings
        common = sorted(s for s in u.keys() & v.keys() if u[s][0] == v[s][0])
        for k, l in combinations(common, 2):
            if (int(k in SITES) + int(l in SITES)) != (1 if more else 2) or u[k][
                0
            ] == u[l][0]:
                continue
            z = np.subtract(features(a)[1:], features(b)[1:])
            raw = np.array([(u[s][1] - v[s][1]) / cal[s].scales[s] for s in (k, l)])
            residual = np.array(
                [cal[s].residual(a, s) - cal[s].residual(b, s) for s in (k, l)]
            )
            rows.append(Row((i, j), (u[k][0], u[l][0]), (k, l), z, raw, residual))
    return rows


def weights(rows):
    count = Counter(r.donors for r in rows)
    return np.array([1 / count[r.donors] for r in rows])


def slope(x, w):
    return 2 * (w @ (x[:, 0] * x[:, 1])) / (w @ np.sum(x * x, 1))


def regression(x, y, w, z):
    w = w / w.sum()
    scale = np.sqrt(w @ x**2)
    scale[scale < 1e-9] = np.inf
    a = x / scale
    return (z / scale) @ np.linalg.solve(
        (a.T * w) @ a + 0.1 * np.eye(a.shape[1]), (a.T * w) @ y
    )


def losses(train, test, rho, *, direction=False):
    w = weights(train)
    src, dst = [np.array([r.residual for r in group]) for group in [train, test]]
    pooled = slope(src, w)
    slopes = {}
    for pair in {r.sites for r in train}:
        idx = np.array([r.sites == pair for r in train])
        if idx.sum() >= 5:
            slopes[pair] = slope(src[idx], w[idx])
    variable = np.array([slopes.get(r.sites, pooled) for r in test])
    err = [
        np.mean((dst - dst[:, ::-1] * np.array(m).reshape(-1, 1)) ** 2, 1)
        for m in (0, rho, pooled, variable)
    ]

    def design(rows):
        # Include both target directions so the regression is symmetric.
        return np.repeat(np.stack([r.z for r in rows]), 2, axis=0), np.stack(
            [r.observed for r in rows]
        ).ravel()

    a, b = design(train)
    c, d = design(test)
    if direction:
        difference = d.reshape(-1, 2)
        base = np.stack([r.baseline for r in test])
        forecasts = [
            base,
            base + rho * dst[:, ::-1],
            base + pooled * dst[:, ::-1],
            difference[:, ::-1],
        ]
    for plus in (False, True):
        x = np.c_[a, b.reshape(-1, 2)[:, ::-1].ravel()] if plus else a
        z = np.c_[c, d.reshape(-1, 2)[:, ::-1].ravel()] if plus else c
        pred = regression(x, b, np.repeat(w, 2), z)
        if direction:
            forecasts.append(pred.reshape(-1, 2))
        err.append(np.mean((pred - d).reshape(-1, 2) ** 2, 1))
    if direction:

        def sign(v):
            return np.where(abs(v) < 1e-10, 0.0, np.sign(v))

        return np.stack(
            [(0.5 + 0.5 * sign(f) * sign(difference)).mean(1) for f in forecasts],
            axis=1,
        ), pooled
    return np.stack(err, axis=1), pooled


def compute(rows, err, cluster):
    idx = np.array([r.donors if cluster == "donor" else r.groups for r in rows])
    labels, ids = np.unique(idx, return_inverse=True)
    ids = ids.reshape(idx.shape)
    n = len(labels)
    loss = err * weights(rows)[:, None]
    total = loss.sum(0)
    incidence = np.zeros((n, len(rows)), int)
    incidence[ids.ravel(), np.repeat(np.arange(len(rows)), idx.shape[1])] = 1
    omit = total - incidence @ loss
    rng = np.random.default_rng(24205)
    draws = []
    for _ in range(100):
        w = rng.multinomial(n, [1 / n] * n, size=100)
        z = np.prod(w[:, ids], axis=2) @ loss
        draws.append(z[np.all(z > 1e-15, axis=1)])
    boot = np.concatenate(draws)

    def pair(i, j):
        return {
            "gain": 100 * (1 - total[i] / total[j]),
            "interval": np.percentile(
                100 * (1 - boot[:, i] / boot[:, j]), [2.5, 97.5]
            ).tolist(),
            "worst_drop": np.min(100 * (1 - omit[:, i] / omit[:, j])),
        }

    return {
        "units": n,
        "draws": len(boot),
        "gains": {
            NAMES[i] + "_vs_" + NAMES[j]: pair(i, j)
            for i, j in ((1, 0), (1, 2), (1, 3), (1, 5), (5, 4))
        },
    }


def describe(rows, err):
    w = weights(rows)
    raw = np.array([np.prod(r.observed) for r in rows])
    return {
        "comparisons": len(rows),
        "pairs": len({r.donors for r in rows}),
        "concordance": float(np.average(0.5 + 0.5 * np.sign(raw), weights=w)),
        "mse": dict(zip(NAMES, np.average(err, axis=0, weights=w), strict=True)),
    }


def disjoint(rows):
    used = set()
    groups = {}
    for r in rows:
        if not used.intersection(r.donors):
            used.update(r.donors)
            groups[r.donors] = []
        if r.donors in groups:
            groups[r.donors].append(np.prod(r.residual))
    p = np.array([np.mean(x) for x in groups.values()])
    rng = np.random.default_rng(24205)
    flips = rng.choice([-1, 1], size=(19999, len(p))) @ p
    return {
        "edges": len(p),
        "positive": int(sum(p > 0)),
        "tail": (1 + int(sum(flips >= p.sum() - 1e-12))) / 20000,
    }


def gtex(folder):
    train, _, test = load(folder, labels={**LABELS, **EXTERNAL, **RESERVED})
    cal = calibrate(train, True)
    rho = RegionalSignal.learn(restrict(train, SITES), cal[SITES[0]]).common
    output = {"rho": rho}
    for name, more, strict in [
        ("primary", False, False),
        ("age_sex", False, True),
        ("reserve", True, False),
    ]:
        a = records(train, cal, more)
        b = records(test, cal, more, strict)
        err, s = losses(a, b, rho)
        output[name] = {
            **describe(b, err),
            "disjoint": disjoint(b),
            "pooled": s,
            **{k: compute(b, err, k) for k in ["donor", "container"]},
        }
    return output


def fgds(folder, rho, adj, *, direction=False):
    z, g, family, ratios = read_fgds(verify(folder, False, FILES) / FILE, adj)
    x = ratios[0].T
    all_rows = []
    errors = []
    for batch in np.unique(g):
        tr = g != batch
        if len(np.unique(family[~tr])) < 2:
            continue
        # Normalize each tissue by its training residual standard deviation.
        a = z - z[tr].mean(0)
        sd = a[tr].std(0)
        a /= np.where(sd > 1e-9, sd, np.inf)
        b = x - x[tr].mean(0)
        expected = a @ np.linalg.solve(
            a[tr].T @ a[tr] + 0.1 * tr.sum() * np.eye(a.shape[1]), a[tr].T @ b[tr]
        )
        e = b - expected
        scales = e[tr].std(0)

        def make(mask, e=e, scales=scales, expected=expected):
            return [
                Row(
                    (i, j),
                    (g[i],),
                    ("blood", "cheek"),
                    z[i] - z[j],
                    (x[i] - x[j]) / scales,
                    (e[i] - e[j]) / scales,
                    (expected[i] - expected[j]) / scales,
                )
                for i, j in combinations(np.flatnonzero(mask), 2)
                if g[i] == g[j] and family[i] != family[j]
            ]

        held = make(~tr)
        loss, _ = losses(make(tr), held, rho, direction=direction)
        all_rows.extend(held)
        errors.extend(loss)
    if direction:
        return all_rows, np.array(errors)
    return {
        **describe(all_rows, np.array(errors)),
        "assay": compute(all_rows, np.array(errors), "assay"),
    }


def study(folder):
    if hashlib.sha256((HERE / "CONTAINERS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    gt = gtex(folder)
    raw = fgds(folder, gt["rho"], False)
    adjusted = fgds(folder, gt["rho"], True)
    checks = [gt["primary"][k]["gains"] for k in ("donor", "container")] + [
        raw["assay"]["gains"]
    ]
    detectable = bool(
        all(d["transfer_vs_demographic"]["interval"][0] > 0 for d in checks)
        and gt["primary"]["disjoint"]["tail"] < 0.05
    )
    better = detectable and all(
        d["transfer_vs_" + k]["interval"][0] > 0
        for d in checks
        for k in ("pooled", "by_pair", "ridge_joint")
    )
    return {
        "plan": PLAN,
        "gtex": gt,
        "fgds": raw,
        "adjusted": adjusted,
        "detectable": detectable,
        "better": better,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    body = json.dumps(clean(study(args.directory)), allow_nan=False, indent=2) + "\n"
    path = HERE / "containers.json"
    if args.check:
        if body != path.read_text():
            raise SystemExit("Matched comparison changed")
        print("Matched checks pass.")
    else:
        path.write_text(body)
