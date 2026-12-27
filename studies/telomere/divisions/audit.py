"""Check the fast algorithm with explicit differences and the linear surrogate with adjusted slopes."""

import numpy as np

from biotwinbench.simulators import telomere_divisions as m
from biotwinbench.simulators.telomere_respiratory import fit


def check(groups, result, shift):
    train = groups[0]

    def pairs(g):
        return np.array(
            [
                (i, j)
                for i, observed in enumerate(g.status)
                if observed
                for j, t in enumerate(g.time)
                if g.time[i] < t
            ]
        ).T

    ijs = [pairs(g) for g in groups]

    def metrics(x, b, ij):
        i, j = ij
        diff = (x[i] - x[j]) @ b
        return [np.log1p(np.exp(-diff)).mean(), np.mean((diff > 0) + 0.5 * (diff == 0))]

    for name in m.MODELS:
        xs = m.design(groups, name)
        i, j = ijs[0]
        b = fit(xs[0][i] - xs[0][j], np.ones(len(i)), 0.3)
        values = [metrics(x, b, ij) for x, ij in zip(xs[1:], ijs[1:], strict=True)]
        np.testing.assert_allclose(values, result["scores"][name], atol=1e-7, rtol=0)
        if name != "link":
            continue
        sd = np.std(train.x["shelterin"] * train.x["polymerase"])
        for k, g in enumerate(groups[1:]):
            linear = b[:-1].copy()
            for a, c in (m.LINK, m.LINK[::-1]):
                linear[m.ALL.index(a)] += b[-1] * g.x[c].mean() / sd
            x = np.column_stack([g.x[t] for t in m.ALL])
            err = metrics(x, linear, ijs[k + 1])[0]
            gain = 100 * (1 - values[k][0] / err)
            np.testing.assert_allclose(
                gain, shift["full_vs_linear"][k][0], atol=1e-7, rtol=0
            )
