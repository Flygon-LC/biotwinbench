"""Alternative fits by augmented least squares and exact sign checks by enumeration."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_repeat import compare, equal_groups, predict

from .sources import HERE

NOTE = "63f8775ff438146991c6c022bb781aac596414af12ed505b2afb4a9ca30d594c"


def verify_fit(d):
    """Check nested refits on the primary outcome. Independent ridge solver."""
    y, g, t, a, b, delta = [
        d[k] for k in ("target", "group", "tech", "ont", "assembly", "distance")
    ]
    actual = predict(d)

    def literal(x, z, train, test, k):
        # Solve in raw units with centered penalty rows and an unpenalized constant.
        u = x[train]
        zz = z[train]
        count = np.array([np.sum(g[train] == j) for j in g[train]])
        w = 1.0 / count
        w /= w.sum()
        center = np.average(u, weights=w, axis=0)
        sd = np.sqrt(np.average((u - center) ** 2, weights=w, axis=0))
        offset = np.average(zz, weights=w)
        if np.isinf(k):
            return np.full(test.sum(), offset)
        mat = np.vstack([(u - center) * np.sqrt(w[:, None]), np.diag(np.sqrt(k) * sd)])
        rhs = np.r_[(zz - offset) * np.sqrt(w), np.zeros(len(sd))]
        return offset + (x[test] - center) @ np.linalg.lstsq(mat, rhs, rcond=None)[0]

    for name, x in [("tech", t), ("sensor", np.column_stack([t, a, b]))]:
        for offset, tag in [(0, ""), (delta, "_offset")]:
            z = y - offset
            pred = np.zeros_like(y)
            for h in np.unique(g):
                tr = g != h

                def mse(k, tr=tr, x=x, z=z):
                    return np.mean(
                        [
                            np.mean(
                                (literal(x, z, tr & (g != j), g == j, k) - z[g == j])
                                ** 2
                            )
                            for j in np.unique(g[tr])
                        ]
                    )

                chosen = min([np.inf, 10, 1, 0.1, 0.01], key=mse)
                pred[~tr] = literal(x, z, tr, ~tr, chosen)
            np.testing.assert_allclose(
                pred + offset, actual[name + tag], rtol=0, atol=1e-5
            )
    return actual


def chance(signed):
    """One-sided exact tail for signed sums. Count ties as extreme."""

    def sums(a):
        x = np.zeros(1)
        for v in a:
            x = np.concatenate([x + v, x - v])
        return x

    left, right = np.array_split(signed, 2)
    b = np.sort(sums(right))
    a = sums(left)
    eps = 1e-12 * sum(abs(signed))
    num = (len(b) - np.searchsorted(b, sum(signed) - a - eps)).sum()
    return [int(num), 2 ** len(signed), num / 2 ** len(signed)]


def run(d, results):
    if sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != NOTE:
        raise ValueError("Changed plan")
    pred = verify_fit(d)
    y, u, g, c = [d[k] for k in ("target", "distance", "group", "chrom")]
    weight = equal_groups(g).mean(0)
    basic = weight @ (y**2)
    mu = weight @ y
    shift = weight @ u
    mult = max(0, (weight @ (y * u)) / (weight @ (u * u)))
    slope = max(0, (weight @ ((y - mu) * (u - shift))) / (weight @ (u - shift) ** 2))

    def gain(f):
        return 100 * (1 - weight @ (y - f) ** 2 / basic)

    levels = {
        "fit_scale": mult,
        "slope": slope,
        "best_scale_gain": gain(mult * u),
        "best_both_gain": gain(mu + slope * (u - shift)),
        "mean_distance_gain": gain(shift),
        "fixed": gain(u),
        "expected_random_gain": 100 * (2 * mu * u.mean() - np.mean(u * u)) / basic,
    }
    tests = results["tests"]["main"]
    np.testing.assert_allclose(levels["fixed"], tests["gain"]["distance"][0], atol=1e-6)
    for name, v in pred.items():
        np.testing.assert_allclose(
            tests["rmse"][name], np.sqrt(weight @ (v - y) ** 2), atol=1e-6
        )
    groups = {}
    for key, h in [("samples", g), ("chromosomes", c)]:
        signed = np.array([sum((weight * u * y)[h == v]) for v in np.unique(h)])

        def spread(k, ref, h=h):
            a = []
            for j in np.unique(h):
                keep = h != j
                w = equal_groups(g[keep]).mean(0)
                a.append(
                    100
                    * (
                        1
                        - w
                        @ (pred[k][keep] - y[keep]) ** 2
                        / (w @ (pred[ref][keep] - y[keep]) ** 2)
                    )
                )
            return [min(a), max(a)]

        values = [equal_groups(g[h != j]).mean(0) @ y[h != j] for j in np.unique(h)]
        groups[key] = {
            "signs": chance(signed),
            "deletion_gap": [min(values), max(values)],
            "deletion_fixed": spread("distance", "zero"),
            "deletion_sensor": spread("sensor_offset", "sensor"),
        }
    strata = {}
    for label, flag in [("19p", (c == 19) & d["p"]), ("other", ~((c == 19) & d["p"]))]:
        v = compare({k: z[flag] for k, z in d.items()})
        strata[label] = {
            k: v[k] for k in ("samples", "pairs", "effects", "positive_count")
        }
    return {"plan": NOTE, "checks": groups, "fit": levels, "strata": strata}
