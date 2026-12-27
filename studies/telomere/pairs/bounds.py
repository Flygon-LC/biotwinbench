"""How much does choice between eligible pairs matter? Hindsight sensitivity only."""

from hashlib import sha256

import numpy as np
from scipy.optimize import LinearConstraint, linear_sum_assignment, linprog, milp

from .evaluate import HERE, diff, model, read, report, score

PLAN = "17de9c1fb5b0de953fb823a2e71b3692fe60670f9cb48ec51c6d4b9c858ffbbb"


def graph(x, g, h, limit):
    a, b = np.flatnonzero(h), np.flatnonzero(~h)
    w = x / model.scale(x)
    dx = w[a, None, :] - w[b, :]
    ok = (g[a, None] == g[b]) & (abs(dx[:, :, :3]).max(2) <= limit)
    i, j = np.where(ok)
    edges = np.column_stack([a[i], b[j]])
    incidence = np.zeros((len(x), len(edges)))
    incidence[edges, np.arange(len(edges))[:, None]] = 1.0
    return a, b, i, j, edges, dx[i, j], incidence


def extreme(x, y, g, h, limit):
    a, b, i, j, edges, dx, inc = graph(x, g, h, limit)
    value = 1 + np.sign(diff(y, edges))
    d = (dx**2).mean(1)
    p = model.match(x, g, h, limit)
    n = len(p)
    if not n:
        return {"n": 0}
    cost = float(np.sum(np.mean((diff(x, p) / model.scale(x)) ** 2, axis=1)))

    def assignment(c):
        matrix = np.full((len(a), len(b)), (1.0 + max(c)) * (n + 1))
        matrix[i, j] = c
        u, v = linear_sum_assignment(matrix)
        valid = matrix[u, v] <= max(c)
        if valid.sum() != n:
            raise ValueError("Cardinality")
        return np.column_stack([a[u[valid]], b[v[valid]]])

    result = {"n": n, "eligible": len(edges), "cost": cost}
    for name, sgn in [("fewest", 1), ("most", -1)]:
        wins = sgn * value
        opt = assignment((wins - wins.min()) * (n * d.max() + 1) + d)
        linear = linprog(
            wins,
            A_ub=inc,
            b_ub=np.ones(len(x)),
            A_eq=np.ones((1, len(edges))),
            b_eq=[n],
        )
        v = float((1 + np.sign(diff(y, opt))).sum())
        if not linear.success or abs(linear.fun - sgn * v) > 1e-6:
            raise ValueError("LP mismatch")
        result[name] = [
            v / 2,
            float(np.sum(np.mean((diff(x, opt) / model.scale(x)) ** 2, axis=1))),
        ]
    # Can another optimal matching drop even one selected edge?
    present = np.zeros((len(x), len(x)))
    present[p[:, 0], p[:, 1]] = 1
    other = linprog(
        present[edges[:, 0], edges[:, 1]],
        A_ub=inc,
        b_ub=np.ones(len(x)),
        A_eq=np.stack((np.ones(len(d)), d)),
        b_eq=[n, cost],
    )
    if not other.success:
        raise ValueError("Optimum check failed")
    result["unique"] = bool(other.fun > n - 0.5)
    return result


def balance(x, y, g, h):
    *_, edges, dx, inc = graph(x, g, h, 1.0)
    if not len(edges):
        return {"pairs": 0}, edges
    # For fixed 0/1 person selections the assignment polytope has integral
    # vertices. Branch only on people. Re-solve their assignment exactly.
    n, m = len(x), len(edges)
    signed = (x - x.mean(0)) / model.scale(x) * np.where(h, 1.0, -1.0)[:, None]
    constraints = [
        LinearConstraint(np.c_[np.eye(n), -inc], 0, 0),
        LinearConstraint(np.c_[signed.T - 0.05, np.zeros((x.shape[1], m))], ub=0),
        LinearConstraint(np.c_[-signed.T - 0.05, np.zeros((x.shape[1], m))], ub=0),
    ]

    def solve(c):
        opt = milp(
            np.r_[np.zeros(n), c],
            integrality=np.r_[np.ones(n), np.zeros(m)],
            bounds=(0.0, 1.0),
            constraints=constraints,
            options={"mip_rel_gap": 0.0, "time_limit": 180},
        )
        if not opt.success:
            raise ValueError(f"Balance solver could not certify optimum {opt.mip_gap}")
        selected = opt.x[:n] > 0.5
        a, b = np.flatnonzero(selected & h), np.flatnonzero(selected & ~h)
        cost = np.full((n, n), np.inf)
        cost[edges[:, 0], edges[:, 1]] = c
        i, j = linear_sum_assignment(cost[np.ix_(a, b)])
        used = np.zeros((n, n), bool)
        used[a[i], b[j]] = True
        keep = used[edges[:, 0], edges[:, 1]]
        if len(a) != len(b) or abs(opt.fun - c[keep].sum()) > 1e-6:
            raise ValueError("Inconsistent assignment")
        if (
            np.max(np.abs(dx[keep].sum(0))) > keep.sum() * 0.1 + 1e-7
            or len(np.unique(edges[keep])) != 2 * keep.sum()
        ):
            raise ValueError("Infeasible")
        return edges[keep]

    count = len(solve(-np.ones(len(edges))))
    if not count:
        return {"pairs": 0}, edges[:0]
    constraints.append(
        LinearConstraint(np.r_[np.ones(n), np.zeros(m)], 2 * count, 2 * count)
    )
    best = solve((dx**2).mean(1))
    result = report(y, best, x)
    for k, direction in [("fewest", 1), ("most", -1)]:
        q = solve(np.sign(diff(y, edges)) * direction)
        result[k] = float(((1 + np.sign(diff(y, q))) / 2).sum())
    return result, best


def direct(x, y, pairs):
    out, chosen = model.crossfit(x, y, pairs, 410)
    folds = model.folds(len(x), pairs, 410)
    for k, code in enumerate(chosen):
        fit = folds != k
        n = fit.sum()
        if code == 0:
            pred = y[fit].mean()
        else:
            family, index = divmod(code - 1, 5)
            u, v = list(model.grids(x[fit], x[~fit]))[family]
            a = np.block(
                [
                    [u + np.eye(n) * n * model.PENALTY[index], np.ones((n, 1))],
                    [np.ones((1, n)), np.zeros((1, 1))],
                ]
            )
            weights = np.linalg.solve(a, np.r_[y[fit], 0.0])
            pred = v @ weights[:-1] + weights[-1]
        np.testing.assert_allclose(out[~fit], pred, rtol=1e-8, atol=1e-8)


def build(folder, download=False):
    if sha256((HERE / "BOUNDS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    ds, _ = read(folder, download)
    result = {"plan": PLAN}
    for name in ("uk", "spain"):
        x, y, g, z = (ds[name][i] for i in ("x", "y", "group", "z"))
        if name == "uk":
            keep = g > 0
            x, y, g, z = np.c_[x[keep, :-1], g[keep]], y[keep], g[keep], z[keep]
        else:
            g = x[:, 4] + 2 * x[:, 5] + 4 * x[:, 6]
        for dose in [False, True]:
            keep = (z > 0) if dose else np.ones(len(z), bool)
            xx, yy, gg, zz = x[keep], y[keep], g[keep], z[keep]
            h = zz > (np.median(zz) if dose else 0.0)
            row = {str(cap): extreme(xx, yy, gg, h, cap) for cap in (0.5, 1, 2)}
            if not dose:
                p = model.match(xx, gg, h)
                for a in (xx, np.c_[xx, zz]):
                    direct(a, yy, p)
                row["balanced"], p = balance(xx, yy, gg, h)
                if len(p) >= 15:
                    row["refit"] = score(xx, yy, zz, p, 410)[1]
            result[name + ("_dose" if dose else "_present")] = row
    return result
