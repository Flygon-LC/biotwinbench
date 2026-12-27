"""Historical blood measurements. Group-aware, nested refitting of SBS9 associations."""

from hashlib import sha256

import numpy as np

from studies.telomere.rearrangement import sources as old

from .sources import HERE

PLAN = "aedfe9a0ea97a962a38d1a5c85a8fb4dabaf48392b021ab26e47a7ee1837aabf"
WORK = "41586_2022_5072_MOESM4_ESM.xlsx"


def prepare(folder, download):
    import openpyxl

    paths = old.fetch(folder / "paired", download)
    u = old.uk(paths)
    s = old.spain(paths)
    flags = old.sheet(paths["clinical"], "Table S26", 3, 487)
    counts = old.sheet(paths["clinical"], "Table S3", 3, 487)
    # Columns 2 and 3 of S3 are indels and copy changes. Assay fields are outcomes only.
    selected = [k for k in sorted(counts) if counts[k][15] != "NA"]
    changes = np.asarray([[counts[k][2], counts[k][3]] for k in selected], float)
    np.testing.assert_array_equal(changes[:, 1], u[:, 5])
    np.testing.assert_array_equal([counts[k][1] for k in selected], u[:, 1])
    np.testing.assert_array_equal([flags[k][5] for k in selected], u[:, 2])
    sanger = np.array(
        [flags[k][3] is not None for k in sorted(flags) if counts[k][15] != "NA"]
    )
    a = {
        "uk": {
            "x": np.column_stack(
                [np.log1p(u[:, :2]), u[:, 9:], np.log1p(changes), u[:, 8]]
            ),
            "y": np.log(u[:, 3]),
            "normal": np.log(u[:, 4]),
            "z": u[:, 2],
            "g": np.arange(len(u)),
            "length": np.log(u[:, 6]),
            "status": u[:, 8],
            "sanger": sanger,
        },
        "spain": {
            "x": np.column_stack([np.log1p(s[:, :2]), s[:, 7:]]),
            "y": np.log(s[:, 3]),
            "normal": np.log(s[:, 4]),
            "z": s[:, 2],
            "g": np.arange(len(s)),
            "status": np.zeros(len(s)),
        },
    }
    for k, arr in a.items():
        if (
            not np.isfinite(arr["normal"]).all()
            or not np.isfinite(arr["y"]).all()
            or not np.isfinite(arr["x"]).all()
        ):
            raise ValueError("Missing information in " + k)
    w = openpyxl.load_workbook(folder / WORK, read_only=True, data_only=True)
    try:
        rows = [
            r
            for r in w["S3_genome_info"].iter_rows(min_row=5, values_only=True)
            if r[3] == "Memory_B"
        ]
    finally:
        w.close()
    v = np.array([[r[i] for i in [1, 5, 6, 7, 12]] for r in rows], float)
    a["memory"] = {
        "x": np.column_stack([np.log(v[:, [0, 3]]), v[:, 1]]),
        "y": np.log(v[:, 2]),
        "z": v[:, 4],
        "g": np.unique([r[2] for r in rows], return_inverse=True)[1],
        "status": np.zeros(len(v)),
        "tonsil": np.array([r[4] == "tonsil" for r in rows]),
    }
    return a


def weight(g):
    _, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    return 1 / (len(n) * n[inv])


def folds(g, seed):
    ids = np.random.default_rng(seed).permutation(np.unique(g))
    if len(ids) < 2:
        raise ValueError("Too few groups")
    for fold in np.array_split(ids, min(len(ids), 5)):
        yield np.isin(g, fold)


def scale(x, tr, w):
    dx = x - w @ x[tr]
    sd = np.sqrt(w @ (dx[tr] ** 2))
    sd[sd < 1e-9] = 1
    return dx / sd, sd


def paths(x, y, z, train, test, g, quadratic):
    w = weight(g[train])
    xx, _ = scale(x, train, w)
    if quadratic:
        i, j = np.triu_indices(x.shape[1])
        xx = np.column_stack([xx, xx[:, i] * xx[:, j]])
    if z is not None:
        xx = np.column_stack([xx, z])
    xx, sd = scale(xx, train, w)
    a = xx[train]
    mu = w @ y[train]
    b = (a.T * w) @ (y[train] - mu)
    gram = (a.T * w) @ a
    params = np.linalg.solve(
        gram + np.eye(len(sd)) * np.logspace(-3, 1, 5)[:, None, None], b[:, None]
    )[:, :, 0]
    pred = xx[test] @ params.T + mu
    return np.column_stack([pred, np.full(test.sum(), mu)]), np.r_[
        params[:, -1] / sd[-1], 0.0
    ]


def fit(x, y, z, g, quad, mask, seed):
    costs = []
    for held in folds(g[mask], seed):
        test = np.zeros_like(mask)
        test[mask] = held
        p, _ = paths(x, y, z, mask & ~test, test, g, quad)
        costs.append(weight(g[test]) @ ((p - y[test, None]) ** 2))
    best = 5 - np.argmin(np.mean(costs, 0)[::-1])
    p, b = paths(x, y, z, mask, ~mask, g, quad)
    return p[:, best], b[best]


def design(d, mode):
    keep = np.ones(len(d["g"]), bool)
    if mode == "sanger":
        keep = d["sanger"]
    if mode == "length":
        keep = np.isfinite(d["length"])
    if mode == "trim":
        keep = d["z"] <= np.quantile(d["z"], 0.95)
    if mode == "outside":
        keep = ~d["tonsil"]
    if mode == "short":
        keep = d["y"] <= np.log(15000)
    if mode == "within":
        keep = np.bincount(d["g"])[d["g"]] >= 3
    x, g, z, status, y = [d[k][keep].copy() for k in ("x", "g", "z", "status", "y")]
    if mode == "length":
        y = d["length"][keep]
    if mode == "normal":
        y = d["normal"][keep]
    elif "normal" in d:
        x = np.column_stack([x, d["normal"][keep]])
    if mode == "omit":
        x = np.delete(x, -2, axis=1)
        status[:] = 0
    if mode == "within":
        for j in np.unique(g):
            for values in (x, z, y):
                values[g == j] -= values[g == j].mean(0)
    if mode == "flag":
        x = np.column_stack([x, z > 0])
        status = status + 2 * (z > 0)
    if (
        not np.all(np.isfinite(x))
        or not np.isfinite(y).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Nonfinite measurement")
    return x, y, z, g, status


def calibrate(data, quad=False):
    x, y, z, g, _ = data
    return fit(x, y, z, g, quad, np.ones(len(y), bool), 55430)[1]


def summarize(data, external, quad=False, seed=55401, brief=False):
    x, y, z, g, strata = data
    hat = {k: np.zeros(len(y)) for k in ["base", "local", "presence", "fixed"]}
    beta = np.zeros(len(y))
    fold = np.zeros(len(y), int)
    for i, test in enumerate(folds(g, seed)):
        fold[test] = i

        def train(outcome, extra=None, test=test, i=i):
            return fit(x, outcome, extra, g, quad, ~test, seed + 1 + i)

        hat["base"][test] = train(y)[0]
        hat["local"][test], beta[test] = train(y, z)
        hat["presence"][test] = train(y, np.column_stack([z > 0]))[0]
        hat["fixed"][test] = train(y - external * z)[0] + external * z[test]
    ids, idx, count = np.unique(g, return_inverse=True, return_counts=True)
    losses = {k: np.bincount(idx, (pred - y) ** 2) / count for k, pred in hat.items()}
    if brief:
        return {
            k: 100 * (1 - losses[k].mean() / losses["base"].mean())
            for k in ["local", "fixed"]
        }
    rng = np.random.default_rng(55402)
    w = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), 10000) / len(ids)
    result = {
        "n": len(y),
        "groups": len(ids),
        "external": external,
        "rmse": {k: float(np.sqrt(v.mean())) for k, v in losses.items()},
    }
    for name, which, reference in [
        ("fixed", "fixed", "base"),
        ("local", "local", "base"),
        ("presence", "presence", "base"),
        ("vs_local", "fixed", "local"),
        ("vs_presence", "local", "presence"),
    ]:
        a = losses[which]
        b = losses[reference]
        result[name] = [
            100 * (1 - a.mean() / b.mean()),
            *np.percentile(100 * (1 - (w @ a) / (w @ b)), [2.5, 97.5]),
        ]
    fake = np.zeros((999, len(y)))
    for h in np.unique(fold):
        for s in np.unique(strata):
            ix = (fold == h) & (strata == s)
            fake[:, ix] = z[ix][np.argsort(rng.random((len(fake), ix.sum())), axis=1)]
    for key, k in [("local", beta), ("fixed", external)]:
        err = hat[key] - y + k * (fake - z)
        result[key + "_shuffled_as_good"] = int(
            np.sum(err**2 @ weight(g) <= losses[key].mean() + 1e-13)
        )
    return result


def run(folder, download=False):
    if sha256((HERE / "SIGNATURE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    a = prepare(folder, download)
    results = {"plan": PLAN}
    passed = True
    ahead = True
    for label, other in [("spain", "uk"), ("uk", "spain"), ("memory", None)]:
        cases = {}
        modes = ["main", "quadratic"] + (
            ["within", "short", "outside"]
            if other is None
            else ["normal", "flag", "trim"]
        )
        if label == "uk":
            modes += ["sanger", "length", "omit"]
        for mode in modes:
            q = mode == "quadratic"
            current = design(a[label], mode)
            source = (
                design(a[other], mode if mode in ["flag", "normal", "trim"] else "main")
                if other
                else None
            )
            b = calibrate(source, q) if other else 0.0
            r = summarize(current, b, q)
            if not other:
                for k in ["fixed", "vs_local", "external", "fixed_shuffled_as_good"]:
                    del r[k]
                del r["rmse"]["fixed"]
            if mode == "flag" or mode == "within":
                for k in ["presence", "vs_presence"]:
                    del r[k]
                del r["rmse"]["presence"]
            cases[mode] = r
            if other and mode == "main":
                ahead = ahead and r["vs_local"][1] > 0
                passed = (
                    passed
                    and b > 0
                    and all(r[k][0] >= 2 and r[k][1] > 0 for k in ["local", "fixed"])
                )
                checks = [
                    summarize(current, b, seed=55600 + j, brief=True) for j in range(20)
                ]
                r["fold_checks"] = {
                    k: np.percentile([x[k] for x in checks], [0, 50, 100]).tolist()
                    for k in checks[0]
                }
            if other and mode in ["quadratic", "sanger", "length", "flag"]:
                passed = passed and min(r[k][0] for k in ["local", "fixed"]) > 0
            if other and mode == "normal":
                passed = passed and all(
                    r[k][0] < cases["main"][k][0] for k in ["local", "fixed"]
                )
        results[label] = cases
    results["passed"] = bool(passed)
    results["ahead"] = bool(ahead)
    return results
