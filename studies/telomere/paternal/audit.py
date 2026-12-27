"""Post-score cross-checks using literal refits, subset DP and fixed test errors."""

import numpy as np

from . import external, pairing
from .sources import source


def subset(terms, n):
    # Independent subset recursion for every feasible count. No sorting.
    def extrema(a):
        lo = np.full(len(a) + 1, np.inf)
        hi = -lo
        lo[0] = hi[0] = 0
        for u in a:
            lo[1:] = np.minimum(lo[1:], lo[:-1] + u)
            hi[1:] = np.maximum(hi[1:], hi[:-1] + u)
        return np.array([lo, hi])[:, n:]

    k = min(map(len, terms))
    means = sum(extrema(a)[:, : k - n + 1] for a in terms) / np.arange(n, k + 1)
    return np.array([means[0].min(), means[1].max()])


def check(groups, n, b):
    np.testing.assert_allclose(
        subset(groups, n), [b["lower"], b["upper"]], atol=1e-6, rtol=0
    )


def fit(rows, k):
    y, age, m, f, ma, fa = rows.T
    # Father age alone as fixed offset. Use the sum as a free covariate.
    x = np.column_stack((np.ones(len(y)), age, m, f, ma + fa))
    if k is None:
        x = np.column_stack((x, fa - ma))
        k = 0
    e = []
    for j in range(len(x)):
        i = np.arange(len(x)) != j
        coef = np.linalg.lstsq(x[i], y[i] - k * fa[i], rcond=None)[0]
        e.append(x[j] @ coef + k * fa[j] - y[j])
    return np.sqrt(np.mean(np.square(e)))


def outside(profile, Y, archived):
    n = len(Y)
    rng = np.random.default_rng(52009)
    cols = np.isfinite(Y)
    w = np.ones(n) / cols.sum(1)
    # Calculate each end and each sample's estimates via explicit training masks.
    loss = []
    for j in range(n):
        sample, arm = np.where(cols & (np.arange(n) != j)[:, None])
        e = Y[sample, arm]
        x = np.column_stack((np.ones(len(e)), profile[arm]))
        s = np.sqrt(w[sample])
        beta = np.linalg.lstsq(x * s[:, None], e * s, rcond=None)[0]
        avg = np.average(e, weights=w[sample])
        end = []
        for a in np.where(cols[j])[0]:
            ii = arm == a
            end.append(np.average(e[ii], weights=w[sample[ii]]) if ii.any() else avg)
        delta = Y[j, cols[j]]
        arm_fit = beta[0] + beta[1] * profile[cols[j]]
        loss.append(
            [
                np.mean((delta - p) ** 2)
                for p in [0, 448, profile[cols[j]], avg, end, arm_fit]
            ]
        )
    loss = np.asarray(loss)
    names = ["zero", "fixed", "direct", "mean", "ends", "calibrated"]
    expected = [archived["metrics"]["rmse_" + name][0] for name in names]
    np.testing.assert_allclose(np.sqrt(loss.mean(0)), expected, rtol=0, atol=1e-6)
    samples = rng.multinomial(n, np.ones(n) / n, size=5000) @ loss
    return {
        names[k] + "_vs_" + names[j]: np.percentile(
            100 * (1 - samples[:, k] / samples[:, j]), [2.5, 97.5]
        ).tolist()
        for k, j in [(4, 0), (5, 0), (5, 3), (5, 4), (1, 0)]
    }


def run(folder, a, b, c):
    rows, flag = source(folder)
    for key, data in [("main", rows), ("trimmed", rows[~flag])]:
        for name, k in [
            ("sperm", 28.5),
            ("swap", -28.5),
            ("free", None),
            ("midpoint", 0),
            ("blood", -9.5),
            ("newborn", 16),
        ]:
            np.testing.assert_allclose(
                fit(data, k), a[key]["rmse"][name], atol=1e-6, rtol=0
            )
    panels, ages, tab = pairing.groups(folder)
    for name in ["Long", "Medium"]:
        panels["vs" + name] = panels["Short"] + [-t for t in panels[name]]
    for key, v in panels.items():
        check(v, sum(map(len, v)) - 75 * (len(v) - 1), b["arms"][key])
    for j, v in enumerate(ages):
        # Exhaust the number forced into diagonal cells after filling other slots.
        d = tab[j, j]
        n = min(
            max(0, f + m - d)
            for f in range(d + 1)
            for m in range(d + 1)
            if 0 <= len(v[0]) - f <= sum(tab[j]) - d
            and 0 <= len(v[1]) - m <= sum(tab[:, j]) - d
        )
        check(v, n, b["age_bins"][j]["worst"])
        check(v, d, b["age_bins"][j]["complete"])
    profile, ys = external.read(folder, False)
    # Post-score range of performance for every constant prediction on this panel.
    # Only the two moments of the held-out gap enter this identity.
    results = {}
    for k, y in ys.items():
        means = np.nanmean(y, axis=1)
        ms = np.nanmean(y**2, axis=1).mean()
        results[k] = {
            **outside(profile, y, c[k]),
            "best_constant_bp": means.mean(),
            "oracle_pct": 100 * means.mean() ** 2 / ms,
        }
    return results
