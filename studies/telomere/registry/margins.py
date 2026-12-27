"""Translate a pooled diagnostic total into an order-constrained prediction bound."""

import numpy as np
from scipy.special import xlogy

from biotwinbench.simulators.telomere_registry import conditional_tail, loss, rates


def runs(xs):
    if not len(xs):
        return []
    return [
        [int(a[0]), int(a[-1])]
        for a in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
    ]


def rounded(total, pct):
    values = np.arange(total + 1)
    keep = (2 * pct - 1) * total <= 200 * values
    return values[keep & (200 * values < (2 * pct + 1) * total)]


def prevalence(cm, dm, cd):
    sizes = [*cd.sum((0, 1)), 269]
    possible = [rounded(s, p) for s, p in zip(sizes, [28, 33, 12], strict=True)]
    by_lab = [57 + 65, 21 + 63]
    raw = dm[:, :, 0, 0].sum(0)
    if sum(raw) != cm[:, :, 0, 0].sum():
        raise ValueError("different short totals")
    return {
        "reported_total": sum(by_lab),
        "implied_total_range": [int(sum(a[j] for a in possible)) for j in [0, -1]],
        "table_sizes": list(map(int, sizes)),
        "raw_short": [int(raw[0]), int(raw[1]), int(sum(by_lab) - sum(raw))],
        "possible": [runs(a) for a in possible],
    }


def order(cm, dm, cd):
    # Collapse later exposure, preserving only first diagnosis sizes by lab, and all event counts by lab.
    y = cm.sum(0)
    n = cd.sum(0)
    e = y[:, :, 1].sum(1)
    f = int(dm[:, 0, :, 1].sum())
    counts = (
        np.array(
            np.meshgrid(
                *[
                    np.arange(max(0, b - s[1]), min(s[0], b) + 1)
                    for s, b in zip(n, e, strict=True)
                ]
            )
        )
        .reshape(2, -1)
        .T
    )
    totals = counts.sum(1)
    k = counts * n.sum(1) - n[:, 0] * e
    same = k[:, 0] * k[:, 1] > 0
    out = {"pooled_events": f}
    for log in (False, True):
        both = np.ones(len(counts), bool)
        scores = {}
        for test, name in [(1, "replication"), (0, "discovery")]:
            value = loss(y[test], rates(y[1 - test]), log)
            sizes = n[test]
            v = counts[:, test]
            observed = np.column_stack([v, e[test] - v])
            p = np.where(same[:, None], observed / sizes, e[test] / sizes.sum())
            if log:
                err = -(xlogy(observed, p) + xlogy(sizes - observed, 1 - p))
            else:
                err = observed * (1 - p) ** 2 + (sizes - observed) * p**2
            best = err.sum(1) / sizes.sum()
            both &= best > value
            scores[name] = {
                "marker": value,
                "worst_gain": 100 * (1 - value / best[totals == f].min()),
                "worst_gain_no_total": 100 * (1 - value / best.min()),
                "min_control": best[totals == f].min(),
            }
        scores["guarantee"] = runs(np.setdiff1d(totals, totals[~both]))
        out["log" if log else "brier"] = scores
    return out


def refine(t):
    tail = conditional_tail(t)
    status = {}
    for key, a in [("events", t[:, 0, :, 1].sum(1)), ("short", t[:, 0, 0, 0])]:
        xs = np.unique(a)
        strong = np.array([np.max(tail[a == x]) < 0.05 for x in xs])
        weak = np.array([np.min(tail[a == x]) >= 0.05 for x in xs])
        status[key] = {
            "yes": runs(xs[strong]),
            "no": runs(xs[weak]),
            "unknown": runs(xs[~(strong | weak)]),
        }
    return status
