"""Distinct retrospective survival ordering in Spain. Prognosis remains unverified."""

import numpy as np

from biotwinbench.simulators import telomere_rearrangement as m
from biotwinbench.simulators.telomere_respiratory import fit, loss

from .evaluate import clean, gain


def paired(x, t, d, mask, scale):
    i, j = np.where(
        (t[:, None] < t[None, :]) & (d[:, None] == 1) & mask[:, None] & mask[None, :]
    )
    return (x[i] - x[j]) / scale


def train(x, t, d, mask, p):
    scale = x[mask].std(axis=0)
    z = paired(x, t, d, mask, np.where(scale < 1e-9, 1, scale))
    return fit(z, np.ones(len(z)), p) / np.where(scale < 1e-9, 1, scale)


def forecast(x, t, d):
    folds = m.split(len(x), 29552)
    out = []
    choices = []
    for outer in range(5):
        keep = folds != outer
        inside = m.split(len(x), 2593 + outer)
        total = np.zeros(len(m.GRID))
        for f in range(5):
            val = paired(x, t, d, keep & (inside == f), 1.0)
            if not len(val):
                continue
            b = np.column_stack(
                [train(x, t, d, keep & (inside != f), p) for p in m.GRID]
            )
            total += loss(val @ b).sum(axis=0)
        if np.sum(total) == 0:
            raise ValueError("No tuning pairs")
        p = m.GRID[np.argmin(total)]
        choices.append(p)
        test = paired(x, t, d, ~keep, 1.0)
        out.append(test @ train(x, t, d, keep, p))
    v = np.concatenate(out)
    return {
        "pairs": len(v),
        "penalties": choices,
        "loss": loss(v).mean(),
        "c": credit(v),
    }


def credit(v):
    return ((v > 0) + 0.5 * (v == 0)).mean()


def run(uk, spain):
    a, b = m.Batch(uk, "uk"), m.Batch(spain, "spain")
    known = spain[:, 6] >= 0
    t, d = spain[known, 5:7].T
    u, v = np.where((t[:, None] < t[None, :]) & (d[:, None] == 1))
    direct = {}
    for k in ["host", "both", "link"]:
        coef, _ = m.ridge(a.features(k), a.y, np.ones(a.n), a.folds)
        direct[k] = m.predict(coef, b.features(k))[known]
    direct["observed"] = b.y[known]
    fixed = {k: credit(x[u] - x[v]) for k, x in direct.items()}
    counts = np.random.default_rng(25252).multinomial(
        len(t), np.ones(len(t)) / len(t), size=2000
    )
    w = counts[:, u] * counts[:, v]

    def rates(x):
        z = x[u] - x[v]
        return (w @ ((z > 0) + 0.5 * (z == 0))) / w.sum(axis=1)

    diff = rates(direct["both"]) - rates(direct["host"])
    nested = {}
    for flag in (False, True):
        base = b.features("host", local=True)[known]
        if flag:
            base = np.column_stack([base, b.y[known]])
        fits = {"base": forecast(base, t, d)}
        for k, x in [
            ("uk", direct["both"]),
            ("tumor", b.t[known]),
            ("uk_link", direct["link"]),
        ]:
            fits[k] = forecast(np.column_stack([base, x]), t, d)
            fits[k]["gain"] = gain(fits[k]["loss"], fits["base"]["loss"])
        nested["observed" if flag else "without"] = fits
    return clean(
        {
            "people": len(t),
            "events": int(d.sum()),
            "pairs": len(u),
            "fixed": fixed,
            "fixed_delta": np.quantile(diff, [0.025, 0.975]),
            "nested": nested,
        }
    )
