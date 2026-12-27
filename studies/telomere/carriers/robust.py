"""Post hoc stability of borrowing across diagnoses."""

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from biotwinbench.simulators.telomere_carriers import borrow, deviance

from . import sources as src
from .evaluate import inputs, num


def independent(source_rate, k, n, dest_rate):
    def adjust(rate, z):
        c = np.exp(-abs(z))
        return (
            rate / (rate + (1 - rate) * c)
            if z >= 0
            else rate * c / (1 - rate + rate * c)
        )

    def density(z):
        p = adjust(source_rate, z)
        prob = p**k * (1 - p) ** (n - k)
        return prob * np.exp(-0.5 * (z / 1.5) ** 2) / (1.5 * np.sqrt(2 * np.pi))

    atom = source_rate**k * (1 - source_rate) ** (n - k)

    def integral(fn):
        return quad(fn, -np.inf, np.inf, epsabs=1e-200, epsrel=1e-10)[0]

    total = 0.9 * atom + 0.1 * integral(density)
    return (
        0.9 * atom * dest_rate
        + 0.1 * integral(lambda z: adjust(dest_rate, z) * density(z))
    ) / total


def compare(panel, dest):
    x, o, y, n, f = inputs(panel, dest)
    other = "UK" if dest == "US" else "US"
    k = np.array([r[other][1] for r in panel])
    m = src.DENOM[other][1]
    pf = np.array([r["id"] == 2 for r in panel])
    a = borrow(x[:, 1], k, m, o)
    independent_values = np.array(
        [
            independent(
                (r[other][0] + 0.5) / (src.DENOM[other][0] + 1),
                int(r[other][1]),
                m,
                (r[dest][0] + 0.5) / (src.DENOM[dest][0] + 1),
            )
            for r in panel
        ]
    )
    if np.max(np.abs(independent_values - a)) >= 1e-6:
        raise ValueError("Independent integral failed")
    sparse_loss = deviance(y, n, a)
    ctrl = deviance(y, n, expit(o))
    direct = deviance(y, n, expit(o + x[:, 5]))
    simple = np.where(pf, direct, ctrl)
    groups = np.unique(f)
    rng = np.random.default_rng(2819)
    pick = rng.integers(len(groups), size=(10000, len(groups)))

    def totals(loss):
        return np.array([loss[f == g].sum() for g in groups])[pick].sum(axis=1)

    draws = totals(sparse_loss)
    checks = {}
    for name, b in zip(("control", "direct", "lung_only"), (ctrl, direct, simple)):
        boot = 100 * (1 - draws / totals(b))
        checks[name] = {
            "gain": num(100 * (1 - sparse_loss.sum() / b.sum())),
            "interval": list(map(num, np.quantile(boot, [0.025, 0.975]))),
        }
    # Each source posterior can be evaluated at each target rate.
    table = np.stack([borrow(x[:, 1], k, m, np.full(len(o), offset)) for offset in o])
    if not np.allclose(np.diag(table), a):
        raise ValueError("Mismatched probabilities")
    shuffled = np.broadcast_to(np.arange(len(panel)), (4999, len(panel))).copy()
    for stratum in [0, 1]:
        ii = np.flatnonzero(x[:, 2] == stratum)
        shuffled[:, ii] = rng.permuted(shuffled[:, ii], axis=1)
    null = deviance(y, n, table[np.arange(len(panel)), shuffled]).sum(axis=1)
    return {
        "n": len(y),
        "paired": checks,
        "shuffle_p": num((1 + (null <= sparse_loss.sum() + 1e-9).sum()) / 5000),
        "grid_agrees": True,
        "contribution": {r["label"]: num(v) for r, v in zip(panel, ctrl - sparse_loss)},
    }


def study(panel):
    return {
        dest: {
            "all": compare(panel, dest),
            "without": compare([r for r in panel if r["id"] != 2], dest),
        }
        for dest in src.DENOM
    }
