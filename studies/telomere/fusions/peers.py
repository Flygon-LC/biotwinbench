"""Exploratory removal and isolation of within-group prediction gains."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from biotwinbench.simulators.telomere_fusions import fit, peers
from studies.telomere.fusions.transport import score, tumor_inputs


def compare(data, lookup):
    x, z, y, h, g = tumor_inputs(data, lookup)
    us = np.char.endswith(g, "-US")
    group = np.char.add(np.char.add(g, "/"), h)
    keep = np.isfinite(peers(np.ones(len(y)), group))
    rng = np.random.default_rng(4403)
    result = {}

    def predict(a, b, target, tree):
        if tree:
            m = np.nanmedian(a, axis=0)
            a, b = [np.where(np.isnan(f), m, f) for f in (a, b)]
            return (
                ExtraTreesRegressor(
                    n_estimators=100,
                    min_samples_leaf=10,
                    max_features=0.8,
                    random_state=4402,
                    n_jobs=1,
                )
                .fit(a, target)
                .predict(b)
            )
        return fit(a, target, b, False)

    def center(v, s):
        u = v.copy()
        for k in np.unique(s):
            m = s == k
            u[m] -= u[m].mean(0)
        return u

    for name, test in [("US", us), ("other", ~us)]:
        result[name] = {}
        i = ~test
        j = test & keep
        l = i & keep
        filled = np.where(np.isnan(x), np.nanmedian(x[l], axis=0), x)
        for tree in [False, True]:
            # Predict all then subset, keeping feature order identical to ORIGIN.
            a, b = [
                predict(f[i], f[test], y[i], tree)[keep[test]]
                for f in (x, np.column_stack([x, z]))
            ]
            r = a + peers(b - a, group[j])
            u, v = [
                predict(
                    center(f[l], group[l]),
                    center(f[j], group[j]),
                    center(y[l], group[l]),
                    tree,
                )
                + y[l].mean()
                for f in (filled, np.column_stack([filled, z]))
            ]
            t = y[j]
            w = g[j]
            result[name]["tree" if tree else "ridge"] = {
                "mse": [np.mean((t - f) ** 2) for f in (a, b, r, u, v)],
                "self": score(t, a, b, w, rng),
                "peers": score(t, a, r, w, rng),
                "self_over_peers": score(t, r, b, w, rng),
                "centered": score(t, u, v, w, rng),
                "centered_within": score(
                    *center(np.column_stack([t, u, v]), group[j]).T, w, rng
                ),
            }
    return result
