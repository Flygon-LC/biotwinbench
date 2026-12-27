"""Diagnostic comparison with growth changes and matched transcript panels."""

import csv
import gzip

import numpy as np

from biotwinbench.simulators import telomere_dynamics as sim

from .sources import GENES, PANELS


def alternatives(folder, series):
    """Sample 99 alternative panels within each donor training split."""
    with gzip.open(folder / "tpm.gz", "rt") as f:
        rows = csv.reader(f)
        ids = [int(k.split("_")[0]) for k in next(rows)[1:]]
        genes = []
        values = []
        for gene, *v in rows:
            genes.append(gene)
            values.append(np.asarray(v, float))
    a = np.log2(1 + np.stack(values))
    if not np.isfinite(a).all() or len(set(genes)) != len(genes):
        raise ValueError("Invalid transcript matrix")
    population = np.array([i for i, g in enumerate(genes) if g not in GENES])
    targets = [genes.index(k) for k in PANELS["cycling"].split()]
    for line in sorted({s["line"] for s in series}):
        rng = np.random.default_rng(251226)
        train = [
            ids.index(v["rna_id"])
            for s in series
            if s["line"] != line
            for v in s["visits"]
            if v["rna"] is not None
        ]
        block = a[:, train]
        z = np.stack([block.mean(axis=1), block.std(axis=1)], axis=1)
        z /= z.std(axis=0)
        pools = []
        for i in targets:
            d = np.sum((z[population] - z[i]) ** 2, axis=1)
            pools.append(population[np.argsort(d, kind="stable")[:200]])
        draws = []
        for _ in range(99):
            chosen = []
            for pool in pools:
                chosen.append(rng.choice(pool[~np.isin(pool, chosen)]))
            draws.append(chosen)
        yield line, dict(zip(ids, a[draws].mean(axis=1).T, strict=True))


def controls(folder, series):
    matched = dict(alternatives(folder, series))
    return {f"{a}-{b}": check(series, matched, (a, b)) for a, b in ((1, 4), (5, 9))}


def check(series, matched, bounds):
    groups, x, h, y, pairs = zip(*sim.windows(series, bounds), strict=True)
    x, y = np.array(x), np.array(y)
    growth = np.array(
        [(b["assays"][2] - a["assays"][2]) / (b["p"] - a["p"]) for a, b in pairs]
    )
    ids = np.array([line for line, _ in groups])
    result = {}
    for key, base in (
        ("history", x[:, :13]),
        ("growth", np.column_stack([x[:, :13], growth])),
    ):
        scores = []
        for line in sorted(set(ids)):
            test = ids == line
            training = [s for s in series if s["line"] != line]
            train_groups = [g for g in groups if g[0] != line]
            w = sim.weights([g for g in groups if g[0] == line])
            slope = sim.SignalFilter.calibrate(training, "p")
            residual = y - np.array(
                [slope.forecast(v, gap) for v, gap in zip(h, x[:, 3], strict=True)]
            )

            def mse(
                inputs, test=test, residual=residual, train_groups=train_groups, w=w
            ):
                rule = sim.train(inputs[~test], residual[~test], train_groups)
                return w @ (rule(inputs[test])[:, 0] - residual[test]) ** 2

            values = matched[line]
            changes = np.array(
                [
                    (values[b["rna_id"]] - values[a["rna_id"]]) / (b["p"] - a["p"])
                    for a, b in pairs
                ]
            )
            scores.append(
                [
                    mse(base),
                    mse(np.column_stack([base, x[:, 17]])),
                    *[mse(np.column_stack([base, v])) for v in changes.T],
                ]
            )
        base_mse, cycling, *other = np.mean(scores, axis=0)
        result[key] = {
            "mse": base_mse,
            "cycling": cycling,
            "matched_as_good": int(np.sum(other <= cycling)),
            "matched_median": np.median(other),
            "matched_mse": other,
            "lines_better": int(
                np.sum(np.array(scores)[:, 1] < np.array(scores)[:, 0])
            ),
        }
    return result
