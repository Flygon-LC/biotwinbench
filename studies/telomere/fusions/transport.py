"""Project-held-out and cross-specimen sensitivity analysis."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from biotwinbench.simulators.telomere_fusions import exchange, fit, match
from studies.telomere.fusions.replay import ci, pair_design, rates


def matrix(data, lookup):
    proj, extra = zip(*(lookup[t[8]] for t, b in data), strict=True)
    proj = np.asarray(proj)
    x, z, y, h = pair_design(data, False)
    # Column 4 is tumor chr9. Column 11 is matched control chr9.
    if not np.array_equal(x[:, 11], np.array([b[3] for t, b in data])):
        raise ValueError("column order")
    f = np.array(
        [
            [
                v if type(v) in (float, int) else np.nan
                for v in (r[9], r[10], *r[12:14], *r[17:26])
            ]
            for r in extra
        ]
    )
    f[:, 2:4] = np.log1p(f[:, 2:4])
    state = np.array([[t[17], t[20]] for t, b in data])
    design = np.column_stack([x, f, state, proj[:, None] == np.unique(proj)])
    ctrl = np.array([rates(b) for t, b in data])
    return design, z, y, h, proj, ctrl


def score(y, p, q, g, rng):
    a, b = (p - y) ** 2, (q - y) ** 2
    _, j = np.unique(g, return_inverse=True)
    s = np.bincount(j, weights=a)
    d = np.bincount(j, weights=a - b)
    idx = rng.integers(len(d), size=(4000, len(d)))
    return {
        "n": len(y),
        "projects": len(s),
        "pct": 100 * d.sum() / s.sum(),
        "bounds": ci(100 * d[idx].sum(1) / s[idx].sum(1)),
        "improve": int((d > 0).sum()),
        "omit_min": min(100 * (d.sum() - d) / (s.sum() - s)),
    }


def held(x, z, y, h, g, train, test, rng, *, tree=False, by_type=False, details=False):
    p, q, s = np.full((3, len(y)), np.nan)
    pairs = []
    group = h if by_type else g

    def fit_one(i, j, x):
        if tree:
            med = np.nanmedian(x[i], axis=0)
            a = np.where(np.isnan(x), med, x)
            model = ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=10,
                max_features=0.8,
                random_state=4402,
                n_jobs=1,
            )
            return model.fit(a[i], y[i]).predict(a[j])
        return fit(x[i], y[i], x[j], False)

    for k in np.unique(group[test]):
        i = train & (group != k)
        j = test & (group == k)
        p[j] = fit_one(i, j, x)
        q[j] = fit_one(i, j, np.column_stack([x, z]))
        if details:
            ix = np.flatnonzero(j)
            m = ix[match(h[j], p[j])]
            pairs.append(m)
            znew = z.copy()
            znew[m.ravel()] = z[m[:, ::-1].ravel()]
            s[j] = fit_one(i, j, np.column_stack([x, znew]))
    ans = score(y[test], p[test], q[test], g[test], rng)
    if details:
        m = np.vstack(pairs)
        ans["paired_n"] = 2 * len(m)
        ans["swap_p"] = exchange(y, q, s, m, rng)
        ans["swap_loss_increase"] = (
            (s[test] - y[test]) ** 2 - (q[test] - y[test]) ** 2
        ).mean()
        ans["raw"] = score(
            np.expm1(y[test]), np.expm1(p[test]), np.expm1(q[test]), g[test], rng
        )
        strata = np.char.add(np.char.add(g, "/"), h)
        vals = np.column_stack([y, p, q])
        ok = np.zeros(len(y), bool)
        for label in np.unique(strata[test]):
            keep = (strata == label) & test
            if keep.sum() >= 10:
                ok |= keep
                vals[keep] -= vals[keep].mean(0)
        ans["within"] = score(*vals[ok].T, g[ok], rng)
    return ans


def stress(pairs, lookup, trees):
    data = pairs["blood"] + pairs["tissue"]
    if len({t[8] for t, b in data}) != len(data):
        raise ValueError("overlap")
    x, z, y, h, g, v = matrix(data, lookup)
    blood = np.arange(len(y)) < len(pairs["blood"])
    out = {}
    rng = np.random.default_rng(4402)
    for k, mask in [("blood", blood), ("tissue", ~blood)]:

        def run(a, b, c, mask=mask, **kwargs):
            return held(a, b, c, h, g, mask, mask, rng, **kwargs)

        if trees:
            out[k] = {
                "project": run(x, z, y, tree=True),
                "histology": run(x, z, y, by_type=True, tree=True),
            }
        else:
            out[k] = {
                "project": run(x, z, y, details=True),
                "histology": run(x, z, y, by_type=True),
                "cross": held(x, z, y, h, g, ~mask, mask, rng, details=True),
                "chr9": run(np.delete(x, 11, axis=1), z, x[:, 11]),
                "chr9_input": run(np.delete(x, 4, axis=1), x[:, 4:5], y),
                "direction": run(
                    np.column_stack((x, y, z[:, 2])),
                    z[:, 1:2] - z[:, :1],
                    v[:, 1] - v[:, 0],
                ),
            }
    return out


def tumor_inputs(data, lookup):
    x, z, y, h = pair_design(data, False)
    proj, extra = zip(*(lookup[t[8]] for t, b in data), strict=True)
    return (
        np.column_stack(
            [
                x[:, 1:10],
                [[t[17], t[20]] for t, b in data],
                [r[9] for r in extra],
                h[:, None] == np.unique(h),
            ]
        ),
        z,
        y,
        h,
        np.asarray(proj),
    )


def draw_groups(g, rng):
    groups = np.unique(g)
    return np.concatenate(
        [np.flatnonzero(g == k) for k in rng.choice(groups, len(groups))]
    )


def origins(data, lookup):
    x, z, y, h, g = tumor_inputs(data, lookup)
    xz = np.column_stack([x, z])
    us = np.char.endswith(g, "-US")
    out = {}
    rng = np.random.default_rng(4402)

    def predict(a, i, j, tree):
        if tree:
            m = np.nanmedian(a[i], axis=0)
            model = ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=10,
                max_features=0.8,
                random_state=4402,
                n_jobs=1,
            )
            return model.fit(np.where(np.isnan(a[i]), m, a[i]), y[i]).predict(
                np.where(np.isnan(a[j]), m, a[j])
            )
        return fit(a[i], y[i], a[j], False)

    for name, test in [("US", us), ("other", ~us)]:
        out[name] = {}
        i, j = np.flatnonzero(~test), np.flatnonzero(test)
        for tree in (False, True):
            p, q = [predict(a, i, j, tree) for a in (x, xz)]
            d = score(y[j], p, q, g[j], rng)
            d["mse"] = [np.mean((y[j] - pred) ** 2) for pred in (y[i].mean(), p, q)]
            e = np.column_stack([y[j], p, q])
            ok = np.zeros(len(j), bool)
            strata = np.char.add(np.char.add(g[j], "/"), h[j])
            for r in np.unique(strata):
                ix = strata == r
                if ix.sum() >= 10:
                    e[ix] -= e[ix].mean(0)
                    ok |= ix
            d["within"] = score(*e[ok].T, g[j][ok], rng)
            if not tree:
                draws = []
                for _ in range(2000):
                    a = i[draw_groups(g[i], rng)]
                    b = j[draw_groups(g[j], rng)]
                    u, v = [
                        np.mean((predict(f, a, b, False) - y[b]) ** 2) for f in (x, xz)
                    ]
                    draws.append(100 * (1 - v / u))
                d["refit_ci"] = ci(draws)
            out[name]["tree" if tree else "ridge"] = d
    return out
