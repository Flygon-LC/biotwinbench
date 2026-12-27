"""Post-scoring diagnostics for the simple calibration, with both panels resampled."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_boundary as m

from . import reference


def moments(x, y, g):
    a = np.column_stack([x, y])
    return m.means(a[:, :, None] * a[:, None, :], g)


def fit_many(moms):
    p = moms.shape[1] - 1
    sd = np.sqrt(np.maximum(0, np.diagonal(moms[:, :p, :p], axis1=1, axis2=2)))
    sd[sd < 1e-12] = 1
    a = moms[:, :p, :p] / sd[:, None, :] / sd[:, :, None]
    rhs = moms[:, :p, -1] / sd
    reg = np.array(m.PENALTIES)
    solver = np.linalg.pinv(
        a[:, None] + reg[:, None, None] * np.eye(p), rcond=1e-10, hermitian=True
    )
    return np.einsum("bijk,bk->bij", solver, rhs) / sd[:, None, :]


def loss_many(moms, beta):
    b = np.concatenate((beta, -np.ones((*beta.shape[:-1], 1))), axis=-1)
    return np.einsum("bik,bkj,bij->bi", b, moms, b)


def bootstrap(source, target, cols, d, e):
    def get(data):
        x, y, g, _ = data
        return moments(x[:, cols], y[:, 0], g)

    train = get(source)
    test = get(target)

    def avg(draw, mom):
        return (
            np.einsum("bi,ijk->bjk", draw, mom)
            / np.maximum(1, draw.sum(1))[:, None, None]
        )

    risk = np.zeros((len(d), len(m.PENALTIES)))
    for k in range(5):
        v = np.arange(len(train)) % 5 == k
        beta = fit_many(avg(d[:, ~v], train[~v]))
        risk += loss_many(avg(d[:, v], train[v]), beta) * d[:, v].sum(1)[:, None]
    fitted = fit_many(avg(d, train))[np.arange(len(d)), risk.argmin(axis=1)]
    return loss_many(avg(e, test), fitted[:, None, :])[:, 0], fitted


def recalibrate(data):
    a, b = [m.pairs(data[k]) for k in ("nanopore", "fiber")]
    rng = np.random.default_rng(180)

    def draws(t):
        n = len(np.unique(t[2]))
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 2000)])

    d, e = draws(a), draws(b)
    zero = e @ m.means(b[1][:, 0] ** 2, b[2]) / e.sum(axis=1)
    scores = {"zero": zero}
    for key, cols in [
        ("slope", [6]),
        ("assembly_only", [15]),
        ("technical", m.TECH),
        ("assembly", m.TECH + [15]),
    ]:
        scores[key], beta = bootstrap(a, b, cols, d, e)
        direct = m.select(a[0][:, cols], a[1], a[2])[:, 0]
        np.testing.assert_allclose(beta[0], direct, atol=1e-9)
        if key == "slope":
            slope = beta[:, 0]
    out = {}
    for key, value in scores.items():
        if key == "slope":
            continue
        gain = 1 - scores["slope"] / value
        out[key] = [gain[0], *np.quantile(gain[1:], [0.025, 0.975])]
    out["slope"] = [slope[0], *np.quantile(slope[1:], [0.025, 0.975])]
    return out


def canonical(data):
    cohorts = {}
    for kind, rows in data.items():
        table = []
        for a, b, k in rows:

            def copy_content(arr):
                z = arr.copy()
                z[:, 0] = arr[:, 4]
                return z

            table.append(({t: copy_content(s) for t, s in a.items()}, b, k))
        cohorts[kind] = m.pairs(table)
    out = {}
    for swap in (False, True):
        panels = cohorts if swap else {k: m.pairs(d) for k, d in data.items()}
        x, y, g, _ = panels["nanopore"]
        for name, (xx, yy, gg, c) in panels.items():
            estimates = np.empty_like(yy)
            if name == "fiber":
                estimates = xx[:, [6]] @ m.select(x[:, [6]], y, g)
            else:
                for j in np.unique(g):
                    v = g == j
                    estimates[v] = x[v][:, [6]] @ m.select(x[~v][:, [6]], y[~v], g[~v])
            rng = np.random.default_rng(392)
            n = len(np.unique(gg))
            draws = rng.multinomial(n, np.ones(n) / n, 10000)
            out[name + ("_content" if swap else "_span")] = {
                label: m.compare(
                    yy[:, i], estimates[:, i], np.zeros(len(yy)), gg, c, draws
                )
                for i, label in enumerate(m.OUTCOMES)
            }
    return out


def run(data, paths):
    ref = reference.read(paths)
    quality = recalibrate(data)
    result = {
        "plan": sha256(
            Path(__file__).with_name("TRANSFER.md").read_bytes()
        ).hexdigest(),
        "refit": quality,
        "canonical": canonical(data),
        "reference": {
            str(n): reference.score(ref, quality["slope"][0], n) for n in (5, 3)
        },
    }
    return json.loads(json.dumps(result, default=lambda x: x.tolist(), allow_nan=False))
