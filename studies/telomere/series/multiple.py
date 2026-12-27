"""Nine indicators, correlated samples, no selection among directional forecasts."""

from hashlib import sha256

import numpy as np

from .evaluate import HERE, NAMES, band, model, panel, read, weights
from .predict import compare, run_fold

PLAN = "5f18e905116bdfbbac0e2780789d673cb109a42b593a7fe49c6160c3a686352d"


def sequence(p, is_log):
    _, t, _, _, v, _ = p
    return np.diff(np.log(v) if is_log else v, axis=1) / np.diff(t, axis=1)


def joint(data, panels):
    families = np.unique(np.concatenate([p[0] for p in panels]))
    w = weights(families, 4000, 5881)
    stats = []
    retest = {}
    for j, p in enumerate(panels):
        g, t = p[:2]
        r = sequence(p, j == 0)
        c = model.age_correlation(t[:, 0] - 65, r, w[:, np.searchsorted(families, g)])
        stats.append(np.column_stack((c, c[:, 1] - c[:, 0])))
        five = panel(data, j, 5)
        n = len(five[0])
        r5 = sequence(five, j == 0)
        retest[NAMES[j]] = {
            "n": n,
            "last": model.age_correlation(
                five[1][:, 1] - 65, r5[:, 1:], np.ones((1, n))
            )[0].tolist(),
        }
        if j == 3:
            leave = (g[None, :] != np.unique(g)[:, None]).astype(float)
            held = model.age_correlation(t[:, 0] - 65, r, leave)[:, 1]
            retest[NAMES[j]]["omissions"] = [float(held.min()), float(held.max())]
    estimates = np.stack(stats, axis=1)
    results = {}
    for z, name in enumerate(["adjacent", "separate", "gap"]):
        a = estimates[:, :, z]
        sd = a[1:].std(0, ddof=1)
        crit = float(np.quantile(np.max(abs((a[1:] - a[0]) / sd), axis=1), 0.95))
        results[name] = {
            "mean": band(a.mean(1)),
            "critical": crit,
            "bands": {
                k: [float(x), float(x - y * crit), float(x + y * crit)]
                for k, x, y in zip(NAMES, a[0], sd, strict=True)
            },
        }
    return results, retest


def directional(data, i, j):
    # Build on exactly matched dates. No imputation, and the target is not in extra.
    records = []
    for a in data:
        b = a[np.isfinite(a[:, 4 + i])][:4]
        if len(b) == 4 and np.isfinite(b[:2, 4 + j]).all():
            records.append(b)
    if len(records) < 80:
        return None
    v = np.stack(records)
    extra = v[:, :2, 4 + j : 5 + j]
    return (
        v[:, 0, 0],
        v[:, :, 1],
        v[:, :, 2],
        v[:, 0, 3],
        v[:, :, 4 + i],
        np.log(extra) if j == 0 else extra,
    )


def reduction(scores, a, b):
    return float(100 * (1 - scores[a][0] / scores[b][0]))


def run(folder, download=False):
    if sha256((HERE / "MULTIPLE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    data = read(folder, download)
    panels = [panel(data, j) for j in range(9)]
    bands, late = joint(data, panels)
    point = {}
    checks = {}
    for j, p in enumerate(panels):
        values = []
        for stop in [3, 4]:
            loss, _ = run_fold(
                p, stop, False, 5851, np.ones((1, len(p[0]))), log_target=(j == 0)
            )
            values.append(reduction(loss, "borrowed", "base"))
        point[NAMES[j]] = values
    directions = {}
    for i, k in enumerate(NAMES):
        for j, other in enumerate(NAMES):
            if i == j:
                continue
            p = directional(data, i, j)
            if p is None:
                continue
            scores, _ = run_fold(
                p, 4, True, 5851, np.ones((1, len(p[0]))), log_target=(i == 0)
            )
            key = other + "_to_" + k
            gains = [reduction(scores, "linked", b) for b in ["history", "quadratic"]]
            directions[key] = {"n": len(p[0]), "gains": gains}
            if min(gains) >= 5:
                checks[key] = compare(p, 4, True, log_target=(i == 0))
    a = np.array(list(point.values()))
    return {
        "plan": PLAN,
        "joint": bands,
        "sensitivity": late,
        "forecast": point,
        "mean": a.mean(0).tolist(),
        "better": (a > 0).sum(0).tolist(),
        "links": directions,
        "selected": checks,
        "pheno": compare(panels[3], 4, False, log_target=False),
    }
