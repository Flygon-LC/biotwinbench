"""Paired comparisons. Keep survey microdata in memory and return aggregates only."""

import numpy as np

from biotwinbench.simulators.telomere_cardiorenal import (
    Mapping,
    forecast,
    resample,
    solve,
    survival,
    tune,
    values,
)

from .sources import YEARS

CONTRASTS = [
    ("cystatin", "routine"),
    ("cardiac", "routine"),
    ("joint", "routine"),
    ("joint", "cystatin"),
    ("joint", "cardiac"),
    ("linked", "joint"),
    ("joint_ts", "joint"),
    ("linked_ts", "joint"),
    ("linked_ts", "joint_ts"),
    ("joint", "bnp"),
    ("joint", "troponin"),
    ("routine_ts", "routine"),
]
MODES = (
    "routine",
    "cystatin",
    "cardiac",
    "joint",
    "linked",
    "joint_ts",
    "linked_ts",
    "bnp",
    "troponin",
    "routine_ts",
)
REPS = 1200


def paired(scores):
    """First row is the original fit. Subsequent rows are aligned refits."""
    out = {}
    for model, control in CONTRASTS:
        if not {model, control} <= scores.keys():
            continue
        diff = scores[control] - scores[model]
        pct = 100 * diff / scores[control]
        out[f"{model}_vs_{control}"] = {
            "gain": diff[0],
            "ci": np.quantile(diff[1:], [0.025, 0.975]),
            "pct": pct[0],
            "pct_ci": np.quantile(pct[1:], [0.025, 0.975]),
        }
    return out


def boot(panels, reps):
    rng = np.random.default_rng(31137)
    return [np.vstack([np.ones(len(p.x)), resample(p.unit, reps, rng)]) for p in panels]


def compare(panels, weights, mode, flexible=True, kidney=False):
    """The same frozen fit forecasts all applicable cycles. Draw zero is unweighted."""
    if kidney or mode.endswith("_ts"):
        panels = panels[:2]
    train, *tests = panels
    w, *held = weights[: len(panels)]
    target = [np.log(p.x[:, 17]) if kidney else p.y[:, 1] for p in panels]
    if kidney and mode not in ("routine", "routine_ts"):
        raise ValueError("Kidney target must be excluded")
    x = np.vstack([p.x for p in tests])
    cuts = np.cumsum([len(p.x) for p in tests])[:-1]
    reg = tune(train.x, target[0], train.unit, mode, flexible, binary=not kidney)
    losses = np.empty((len(tests), len(w)))
    reports = []
    for j, row in enumerate(w):
        phat = forecast(
            train.x, target[0], row, x, mode, reg, flexible, binary=not kidney
        )
        for k, pred in enumerate(np.split(phat, cuts)):
            residual = pred - target[k + 1]
            loss = residual**2
            losses[k, j] = np.average(loss, weights=held[k][j])
            if not j:
                reports.append(
                    {
                        "mse": loss.mean(),
                        "bias": residual.mean(),
                        "weighted": np.average(loss, weights=tests[k].weight),
                        "penalty": reg,
                    }
                )
    return reports, losses


def primary(panels, reps=REPS):
    weights = boot(panels, reps)
    report = {}
    for name, modes in [
        ("flexible", MODES),
        ("simple", MODES[:4]),
        ("concurrent", ("routine", "routine_ts")),
    ]:
        results = {}
        for mode in modes:
            settings, loss = compare(
                panels, weights, mode, name != "simple", name == "concurrent"
            )
            for year, data, row in zip(YEARS[1:], settings, loss):
                models, draws = results.setdefault(str(year), ({}, {}))
                models[mode] = data
                draws[mode] = row
        report[name] = {
            year: {"models": models, "contrasts": paired(draws)}
            for year, (models, draws) in results.items()
        }
    return report


def trajectories(panels):
    """Do not use monotonic corrections for the primary ten-year comparison."""
    a, *tests = panels
    out = {}
    for mode in MODES[:7]:
        train_y = a.y
        fits = []
        for y in train_y.T:
            reg = tune(a.x, y, a.unit, mode)
            m = Mapping.fit(a.x, np.ones(len(y)), mode)
            beta = solve(m.transform(a.x), y, np.ones(len(y)), reg)
            fits.append((m, beta, reg))
        for year, b in zip(YEARS[1:], tests, strict=True):
            if year == 2003 and mode.endswith("_ts"):
                continue
            direct = np.column_stack(
                [values(m.transform(b.x), beta) for m, beta, _ in fits]
            )
            projected = 1 - survival(direct)
            out.setdefault(str(year), {})[mode] = {
                "brier": np.mean((projected - b.y) ** 2, axis=0),
                "bias": (projected - b.y).mean(0),
                "penalties": [reg for _, _, reg in fits],
                "crossing_rate": np.any(np.diff(direct, axis=1) < 0, axis=1).mean(),
            }
    return out


def switch(panels):
    """Identical complete cases for the original and alternate assay."""
    datasets = []
    for p in panels:
        good = np.isfinite(p.x[:, 21]) & (p.x[:, 21] > 0)
        datasets.append((p.x[good], p.y[good, 1], p.unit[good]))
    out = {}
    x, y, u = datasets[0]
    for name, col in (("cystatin", None), ("T", 19), ("I", 21)):
        mode = "cystatin" if col is None else "joint"
        train = x.copy()
        if col:
            train[:, 19] = train[:, col]
        reg = tune(train, y, u, mode)
        for year, (test, z, _) in zip(YEARS[1:], datasets[1:], strict=True):
            test = test.copy()
            if col:
                test[:, 19] = test[:, col]
            pred = forecast(train, y, np.ones(len(y)), test, mode, reg)
            out.setdefault(str(year), {"test_n": len(z), "train_n": len(y)})[name] = (
                np.mean((z - pred) ** 2)
            )
    return out


def shuffle(x, rng):
    j = np.arange(len(x))
    groups = x[:, 0] // 5 * 2 + x[:, 1]
    for g in np.unique(groups):
        k = groups == g
        j[k] = rng.permutation(j[k])
    return j


def alignment(panels, n=999):
    """Do the cardiac readings need to belong to the same person?"""
    a, *tests = panels
    y = a.y[:, 1]
    w = np.ones(len(y))
    m = Mapping.fit(a.x, w, "joint")
    reg = tune(a.x, y, a.unit, "joint")
    beta = solve(m.transform(a.x), y, w, reg)
    out = {}
    rng = np.random.default_rng(143385)
    for year, b in zip(YEARS[1:], tests, strict=True):

        def loss(x, p=b):
            return np.mean((values(m.transform(x), beta) - p.y[:, 1]) ** 2)

        observed = loss(b.x)
        shuffled = []
        temp = b.x.copy()
        for _ in range(n):
            temp[:, 18:20] = b.x[shuffle(b.x, rng), 18:20]
            shuffled.append(loss(temp))
        out[str(year)] = {
            "observed": observed,
            "shuffled": np.quantile(shuffled, [0.025, 0.5, 0.975]),
            "at_least_as_good": int(np.sum(shuffled <= observed)),
            "shuffles": n,
        }
    return out


def stress(panels):
    return {
        "survival": trajectories(panels),
        "swapped": switch(panels),
        "alignment": alignment(panels),
    }
