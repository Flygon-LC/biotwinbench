"""Second donor test. One hidden internal measurement per prediction."""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.tissue_telomeres import (
    PENALTIES,
    SITES,
    TARGETS,
    Calibration,
    conditional_weight,
    direct_fit,
    internal_signal,
    pooled_correlation,
    sources_for,
)

from .evaluate import HERE, clean, compare
from .sources import load

NAMES = ("nuisance", "shared", "single", "presence", "joint", "nonlinear")


@dataclass(frozen=True)
class Panel:
    targets: tuple = TARGETS
    sites: tuple = SITES
    rho: float | None = None
    exclude_brain: bool = False

    def sources(self, d, k):
        return sources_for(d, k, self.targets, self.exclude_brain)


def pooled_fit(panel, c, train):
    xy = xx = 0.0
    for d in train:
        pairs = []
        for k in panel.targets:
            src = panel.sources(d, k)
            if src:
                pairs.append(
                    (np.mean([c.residual(d, s) for s in src]), c.residual(d, k))
                )
        if pairs:
            x, y = np.array(pairs).T
            xy += np.mean(x * y)
            xx += np.mean(x * x)
    return xy / xx


def features(panel, c, d, k):
    other = [t for t in panel.targets if t != k]
    src = panel.sources(d, k)
    x = np.array([c.residual(d, t) if t in src else 0.0 for t in other])
    present = [float(t in src) for t in other]
    linear = [*present, *x]
    return {
        "presence": present,
        "joint": linear,
        "nonlinear": [*linear, *x**2, *(a * b for a, b in combinations(x, 2))],
    }


def dataset(panel, c, people, k):
    data = [d for d in people if panel.sources(d, k)]
    rows = [features(panel, c, d, k) for d in data]
    x = {n: np.array([row[n] for row in rows]) for n in NAMES[3:]}
    return x, np.array([c.residual(d, k) for d in data])


def single_fits(panel, c, people, k):
    result = {}
    for s in panel.targets:
        if k == s:
            continue
        x, y = np.array(
            [
                (c.residual(d, s), c.residual(d, k))
                for d in people
                if s in d.readings
                and k in d.readings
                and d.readings[s][0] != d.readings[k][0]
            ]
        ).T
        beta = np.polyfit(x, y, 1)
        result[s] = (np.corrcoef(x, y)[0, 1], beta)
    return result


def fit(panel, train, folds, plates):
    losses = {
        (k, n): np.zeros(len(PENALTIES)) for k in panel.targets for n in NAMES[3:]
    }
    for f in range(5):
        tr = [d for d, j in zip(train, folds, strict=True) if j != f]
        va = [d for d, j in zip(train, folds, strict=True) if j == f]
        c = Calibration.fit(tr, plates, panel.sites)
        for k in panel.targets:
            x, y = dataset(panel, c, tr, k)
            xt, yt = dataset(panel, c, va, k)
            for n in NAMES[3:]:
                b = direct_fit(x[n], y, "direct_pair")
                pred = xt[n] @ b[:, 1:].T + b[:, 0]
                losses[k, n] += (
                    np.sum((pred - yt[:, None]) ** 2, axis=0) * c.scales[k] ** 2
                )
    c = Calibration.fit(train, plates, panel.sites)
    coefs = {}
    for k in panel.targets:
        x, y = dataset(panel, c, train, k)
        for n in NAMES[3:]:
            coefs[k, n] = direct_fit(x[n], y, "direct_pair")[losses[k, n].argmin()]
    return (
        c,
        panel.rho if panel.rho is not None else pooled_correlation(c, train),
        coefs,
        {k: single_fits(panel, c, train, k) for k in panel.targets},
    )


def score(train, folds, test, plates=True, panel=Panel(), stress=False):
    c, rho, coefs, single = fit(panel, train, folds, plates)
    names = NAMES + ("fixed", "pooled") if stress else NAMES
    if stress:
        slope = pooled_fit(panel, c, train)
    err = np.full((len(test), len(panel.targets), len(names)), np.nan)
    swaps = np.full((len(test), len(panel.targets), 3), np.nan)
    groups = defaultdict(list)
    for i, d in enumerate(test):
        for s in panel.targets:
            if s in d.readings:
                groups[s, d.readings[s][0]].append((i, c.residual(d, s)))
    for i, d in enumerate(test):
        for j, k in enumerate(panel.targets):
            src = panel.sources(d, k)
            if not src:
                continue
            base = c.baseline(d, k)
            scale = c.scales[k]
            s = max(src, key=lambda t: single[k][t][0])
            pred = [
                base,
                internal_signal(c, d, k, rho, panel.targets, panel.exclude_brain),
                base + scale * np.polyval(single[k][s][1], c.residual(d, s)),
            ]
            x = features(panel, c, d, k)
            for n in NAMES[3:]:
                b = coefs[k, n]
                pred.append(base + scale * (b[0] + x[n] @ b[1:]))
            if stress:
                pred.extend(
                    [
                        internal_signal(
                            c, d, k, 0.2, panel.targets, panel.exclude_brain
                        ),
                        base + scale * slope * np.mean([c.residual(d, s) for s in src]),
                    ]
                )
            err[i, j] = np.asarray(pred) - d.readings[k][1]
            other = [[v for h, v in groups[s, d.readings[s][0]] if h != i] for s in src]
            if all(other):
                a = err[i, j, 0]
                b = scale * conditional_weight(rho, len(src))
                swaps[i, j] = [
                    a,
                    err[i, j, 1],
                    np.sqrt(
                        (a + b * sum(np.mean(x) for x in other)) ** 2
                        + b * b * sum(np.var(x) for x in other)
                    ),
                ]
    out = compare(err, names, "shared", panel.targets)
    out["rho"] = rho
    if stress:
        out["pooled_slope"] = slope
        rng = np.random.default_rng(8171)
        one = []
        for row in err:
            options = np.flatnonzero(np.isfinite(row[:, 0]))
            if len(options):
                j = rng.choice(options)
                one.append((row[j] / c.scales[panel.targets[j]]) ** 2)
        total = np.sum(one, axis=0)
        out["one_mask_mse_ratio"] = dict(zip(names, total / total[0], strict=True))
    ss = np.nansum(swaps**2, axis=0)
    out["swaps"] = {
        "donors": np.isfinite(swaps[:, :, 0]).any(axis=1).sum(),
        "pairs": np.isfinite(swaps[:, :, 0]).sum(),
    }
    if np.min(np.isfinite(swaps[:, :, 0]).sum(axis=0)) >= 10:
        _, matched, swapped = (ss / ss[:, :1]).mean(axis=0)
        out["swaps"].update(
            matched=matched, swapped=swapped, gain=100 * (1 - matched / swapped)
        )
    return out


def run(folder):
    train, folds, test = load(folder)
    test = [d for d in test if not any(d.eligible(k) for k in TARGETS)]
    main = score(train, folds, test)
    gains = main["gain_over"]
    useful = bool(
        gains["nuisance"][0] >= 5
        and all(gains[k][1] > 0 for k in ("nuisance", "presence", "single"))
        and sum(v["gain"][0] > 0 for v in main["targets"].values()) >= 4
    )
    return {
        "plan": hashlib.sha256((HERE / "INTERNAL.md").read_bytes()).hexdigest(),
        "main": main,
        "no_container": score(train, folds, test, False),
        "multi_passed": useful,
        "shared_passed": bool(
            useful and all(gains[k][1] > 0 for k in ("joint", "nonlinear"))
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(run(args.directory))
    if args.check:
        if result != json.loads((HERE / "internal.json").read_text()):
            raise SystemExit("Mismatch with the archive")
        print("Internal reconstruction replay matches.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
