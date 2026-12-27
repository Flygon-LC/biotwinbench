"""Secondary common-slope and allocation checks."""

import numpy as np

from biotwinbench.simulators.telomere_registry import (
    loss,
    shared_fit,
    stratified_null,
    within,
)
from studies.telomere.registry.replay import bounds, flat, mse_optimal, skill


def totals(t):
    return t.reshape(len(t), 4, 2, 2)


def conditional(t, blocks):
    n = int(t[0, :, :, 0, 1].sum())
    both = stratified_null(totals(t))
    a, b = [stratified_null(totals(v)) for v in blocks]
    tails = np.cumsum(b[:, ::-1], axis=1)[:, ::-1]
    ix = n - np.arange(a.shape[1])
    lookup = tails[:, ix.clip(0, b.shape[1] - 1)]
    lookup[:, ix >= b.shape[1]] = 0
    return {
        "lab_diagnosis": bounds(both[:, n:].sum(1)),
        "plus_exposure": bounds(a @ lookup.T),
    }


def evaluate(t, ipf, blocks):
    ipf_groups = np.stack([v.sum(0) for v in ipf.values()])
    _, _, c, v = within(ipf_groups)
    fixed = c / v
    out = {"ipf_gap": fixed, "conditional": conditional(t, blocks)}
    losses = []
    for name, i in [("replication", 0), ("discovery", 1)]:
        train, test = t[:, i], t[:, 1 - i]
        dx, dy = train.sum(2), test.sum(2)
        a, b = dx[:, :, 1] / dx[:, :, 0], dy[:, :, 1] / dy[:, :, 0]
        simple = loss(dy, a)
        best = mse_optimal(dy)
        recalib = np.where(
            (a[:, 0] - a[:, 1]) * (b[:, 0] - b[:, 1]) > 0,
            best,
            mse_optimal(dy.sum(1, keepdims=True)),
        )
        shared, external = [
            loss(flat(test), np.clip(shared_fit(train, s).reshape(-1, 4), 0, 1))
            for s in (None, fixed)
        ]
        _, _, cross, var = within(test)
        _, _, tc, tv = within(train)
        n = int(dy[0, :, 0].sum())
        diagnostic = best + (fixed**2 * var - 2 * fixed * cross) / n
        a = np.stack([simple, best, recalib, shared, external, diagnostic])
        losses.append((n, a, cross, var))
        out[name] = {"training_gap": bounds(tc / tv)}

    def summary(a, cross, var):
        simple, best, recalib, shared, external, diag = a
        return {
            "shared_gain": bounds(skill(shared, simple)),
            "ipf_gain": bounds(skill(external, simple)),
            "shared_vs_test": bounds(skill(shared, best)),
            "ipf_vs_test": bounds(skill(external, best)),
            "shared_vs_recal": bounds(skill(shared, recalib)),
            "diagnostic": bounds(skill(diag, best)),
            "slope_upper_bounds": bounds(2 * cross / var),
        }

    pooled = sum(n * a for n, a, _, _ in losses) / sum(n for n, *_ in losses)
    out["pooled"] = summary(
        pooled, sum(l[2] for l in losses), sum(l[3] for l in losses)
    )
    for k, (_, a, x, v) in zip(["replication", "discovery"], losses, strict=True):
        out[k].update(summary(a, x, v))
    return out
