"""Check first-to-last ranking and whether matched RNA samples matter."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from biotwinbench.simulators.telomere_response import (
    center,
    cross_half,
    percentile,
    wrong_sample,
)

from .cohort import modules, read
from .external import load


def partition(err, blocks, w):
    total = float(w @ err**2)
    between = float(
        sum(w[i].sum() * np.average(err[i], weights=w[i]) ** 2 for i in blocks)
    )
    return {"total": total, "between": between, "within": total - between}


def bootstrap(blocks, w, rng):
    mat = np.zeros((5000, len(w)))
    for i in blocks:
        mat[:, i] = (
            rng.multinomial(len(i), np.ones(len(i)) / len(i), size=len(mat)) * w[i]
        )
    return mat


def study_weights(d, keys):
    w = np.zeros(len(d.study))
    for i in keys:
        region = d.region[i]
        w[d.keys[i]] = 1 / (sum(d.region == region) * len(d.keys[i]))
    return w / w.sum()


def compute(folder):
    d, _, _, _, y, _, x, m, c, j, names, _genes, panels, _ = load(folder, False)
    t, r, age, _, a, _, z, v, h, _, _, _, _, delta = load(folder, True)
    rng = np.random.default_rng(414)
    pick = r == "late"
    raw = [
        row.split()
        for row in (Path(folder) / "early").read_text().splitlines()
        if row.startswith("SDY1276")
    ]
    if len(raw) != sum(pick):
        raise ValueError("Unmatched cohort")
    # Sex and batch are one-to-one as checked during extraction.
    group = np.array([int(row[2]) for row in raw])
    blocks = [np.flatnonzero(group == i) for i in [0, 1]]
    w = np.ones(len(group)) / len(group)
    truth = a[pick]
    clinical = z["clinical"][pick]
    expression = z["week"][pick, clinical.shape[1] :]

    def frozen(k, b):
        return d.forecast(x[k], y, frozen=b)[0]

    ref = frozen("clinical", clinical) - truth
    err = frozen("week", np.c_[clinical, expression]) - truth
    remain = frozen("week", np.c_[clinical, np.zeros_like(expression)]) - truth
    contribution = err - remain
    same = wrong_sample(err, contribution, blocks, w, 5000, rng)
    across = wrong_sample(err, contribution, [np.arange(len(err))], w, 5000, rng)

    def describe(base, actual):
        loss = partition(actual, blocks, w)
        base_loss = partition(base, blocks, w)
        relative = 100 * (1 - (bmat @ actual**2) / (bmat @ base**2))
        return {
            "control": base_loss,
            "fit": loss,
            "gain": 100 * (1 - loss["total"] / base_loss["total"]),
            "interval": np.quantile(relative, [0.025, 0.975]).tolist(),
        }

    bmat = bootstrap(blocks, w, rng)
    # Recompute the gene-level z-scores inside the arm, before panel averaging.
    start = read(folder, True)[-2]
    local = modules(SimpleNamespace(keys=blocks), (start + delta)[pick], panels[:6])[0]
    y2 = np.empty_like(truth)
    b2 = np.empty_like(clinical)
    for idx in blocks:
        ranks = [
            np.column_stack(
                [
                    percentile(r)
                    for r in np.array([raw[i][k].split(",") for i in idx], float).T
                ]
            )
            for k in [5, 6]
        ]
        mean = ranks[0].mean(1)
        yr = age[pick][idx]
        b2[idx] = center(
            np.zeros(len(idx)),
            np.c_[
                yr, yr**2, group[idx], mean, ranks[0].min(1), ranks[0].max(1), mean**2
            ],
        )
        y2[idx] = ranks[1].mean(1) - 0.5
    out = {
        "n": len(raw),
        "groups": list(map(len, blocks)),
        "original": describe(ref, err),
        "expression_only": describe(
            ref, frozen("week", np.c_[clinical, local]) - truth
        ),
        "both": describe(
            frozen("clinical", b2) - y2, frozen("week", np.c_[b2, local]) - y2
        ),
        "same": same,
        "across": across,
        "remain": partition(remain, blocks, w),
    }
    out["group_variance_share"] = {
        name: partition(col, blocks, w)["between"] / partition(col, blocks, w)["total"]
        for name, col in zip(
            [*names[:6], "target", "forecast"],
            [*expression.T, truth, err + truth],
            strict=True,
        )
    }
    other = np.empty_like(err)
    for idx in blocks:
        other[idx] = remain[idx] + (contribution[idx].sum() - contribution[idx]) / (
            len(idx) - 1
        )
    pilot = np.unique(np.concatenate(panels[:6]))
    limited = [np.searchsorted(pilot, pp) for pp in panels[:6]]
    xp = (start + delta)[pick][:, pilot]

    def scaled(values):
        return modules(SimpleNamespace(keys=[np.arange(len(values))]), values, limited)[
            0
        ]

    np.testing.assert_allclose(scaled(xp), expression, atol=1e-10)
    srng = np.random.default_rng(415)
    peer = np.stack([cross_half(group, xp, scaled, srng) for _ in range(500)])
    weights = d.forecast(x["week"], y, frozen=np.eye(x["week"].shape[1]))[0]
    cross_error = remain + peer @ weights[-6:]
    avg_error = (cross_error**2).mean(0)
    comparisons = 100 * (1 - (bmat @ avg_error) / (bmat @ err**2))
    from biotwinbench.simulators.telomere_response import personalization

    out["blend"] = personalization(
        err, contribution, blocks, w, 5000, np.random.default_rng(416)
    )
    half_error = (((cross_error + err) / 2) ** 2).mean(0)
    out["blend"]["disjoint_mse"] = float(w @ half_error)
    for label, control in [("disjoint", avg_error), ("personal", err**2)]:
        gain = 100 * (1 - (bmat @ half_error) / (bmat @ control))
        out["blend"]["half_vs_" + label] = [
            float(100 * (1 - (w @ half_error) / (w @ control))),
            *np.quantile(gain, [0.025, 0.975]).tolist(),
        ]
    out["cross_half"] = {
        "mse": float(w @ avg_error),
        "gain": float(100 * (1 - (w @ avg_error) / (w @ ref**2))),
        "split_range": np.quantile(
            100 * (1 - (cross_error**2 @ w) / (w @ ref**2)), [0.025, 0.5, 0.975]
        ).tolist(),
        "over_personal": float(100 * (1 - (w @ avg_error) / (w @ err**2))),
        "paired": np.quantile(comparisons, [0.025, 0.975]).tolist(),
    }
    out["others"] = describe(ref, other)
    eligible = (c.min(0) >= 2) & (h.min(0) >= 2)
    eligible[:8] = False
    eligible[5] = True
    sets = np.flatnonzero(eligible)
    discovery = []
    ext = []
    for k in sets:
        src = np.c_[x["generic"], m[:, k]]
        discovery.append(d.forecast(src, y)[0] - y)
        ext.append(d.forecast(src, y, frozen=np.c_[z["generic"], v[:, k]])[0] - a)
    for label, model, target, key, errors, idxs in [
        ("discovery", d, y, x, discovery, np.arange(len(d.keys))),
        ("transfer", t, a, z, ext, np.flatnonzero(t.region == "IgG")),
    ]:
        w = study_weights(model, idxs)
        sel = w > 0
        w = w[sel]
        blocks = [np.flatnonzero(model.study[sel] == model.names[i]) for i in idxs]
        index = int(np.flatnonzero(sets == j)[0])
        E = np.column_stack(errors)[sel]
        zero = np.c_[key["generic"], np.zeros(len(target))]
        if label == "discovery":
            # Isolate S3 exactly by subtracting the prediction of the same
            # fitted coefficients with only the S3 column masked at test.
            non = np.empty(len(y))
            for region in d.sites:
                keep = d.study.copy()
                xx = x["surface"].copy()
                for who, g in zip(d.keys, d.region, strict=True):
                    if region == g:
                        xx[who, -1] = 0
                p = d.forecast(xx, y)[0]
                mask = np.isin(keep, d.names[d.region == region])
                non[mask] = p[mask]
            baseline = d.forecast(x["generic"], y)[0]
        else:
            non = frozen("surface", zero)
            baseline = frozen("generic", z["generic"])
        valid = E[:, index]
        removed = (non - target)[sel]
        baseline = (baseline - target)[sel]
        wrong = wrong_sample(valid, valid - removed, blocks, w, 5000, rng)
        B = bootstrap(blocks, w, rng)
        scores = B @ (E**2)
        ranks = 1 + np.sum(scores < scores[:, index, None] - 1e-12, axis=1)
        out[label] = {
            "n": len(w),
            "N": len(sets),
            "interval": np.quantile(ranks, [0.025, 0.5, 0.975]).tolist(),
            "first": float(np.mean(ranks == 1)),
            "last": float(np.mean(ranks == len(sets))),
            "wrong": wrong,
            "ref": partition(baseline, blocks, w),
            "fit": partition(valid, blocks, w),
        }
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(compute(sys.argv[1]), indent=2, allow_nan=False))
