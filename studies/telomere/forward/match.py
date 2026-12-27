"""An exploratory comparison between and within 62 Swedish twin families."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_forward import bootstrap_ridge, folds, shared_gap

from .evaluate import ci, gain, samples
from .identity import aligned, scores
from .sources import visit_rows


def pairs(data):
    rows = []
    for _, g in sorted(data.items()):
        if len(g) != 2:
            continue
        early = [v[np.isfinite(v[:, 3])] for v in g.values()]
        if any(not len(v) for v in early):
            continue
        start = max(v[0, 0] for v in early)
        late = [v[np.round(v[:, 0] - start, 3) >= 5] for v in early]
        if any(not len(v) for v in late):
            continue
        visits = np.array([[v[0, :4] for v in wave] for wave in (early, late)])
        if np.max(np.round(np.abs(visits[:, 0, 0] - visits[:, 1, 0]), 3)) > 1:
            continue
        rows.append(visits)
    a = np.array(rows)
    a[:, :, :, 3] = np.log(a[:, :, :, 3])
    np.testing.assert_allclose(a[:, :, 0, 3] - a[:, :, 1, 3], aligned(data)[:, :, 0])
    return a


def match(a, weights, caliper=3, wave=False, gap=False):
    n = len(a)
    signal = a[:, :, :, 3]
    diff = signal[:, :, 0] - signal[:, :, 1]
    twin = scores(diff)
    ii, jj = np.triu_indices(n, 1)
    i = np.repeat(ii, 4)
    j = np.repeat(jj, 4)
    l = np.tile([0, 0, 1, 1], len(ii))
    r = np.tile([0, 1, 0, 1], len(ii))
    delta = a[i, :, l] - a[j, :, r]
    keep = (np.round(abs(delta[:, :, 0]), 3) <= caliper).all(1) & (delta[:, 0, 1] == 0)
    if wave:
        keep &= (
            np.ptp(np.concatenate([a[i, :, :, 2], a[j, :, :, 2]], 2), axis=2) == 0
        ).all(1)
    if gap:
        width = abs(delta[:, 0, 3])
        keep &= (abs(width - abs(diff[i, 0])) <= 0.05) & (
            abs(width - abs(diff[j, 0])) <= 0.05
        )
    i, j = i[keep], j[keep]
    counts = {
        "families": len(np.unique([i, j])),
        "comparisons": len(i),
        "edges": len(np.unique(i * n + j)),
    }
    if counts["families"] < 15:
        return counts
    # Same edge weights for all three scores, summing over eligible cross-pairings.
    levels = signal.mean(2)
    obs = np.array(
        [
            scores(delta[keep, :, 3]),
            (twin[i] + twin[j]) / 2,
            scores(levels[i] - levels[j]),
        ]
    )
    edges, ids = np.unique(i * n + j, return_inverse=True)
    numer = np.array([np.bincount(ids, v) for v in obs])
    denom = np.bincount(ids)
    draws = []
    for batch in np.array_split(weights, 20):
        wt = batch[:, edges // n] * batch[:, edges % n]
        tot = wt @ denom
        good = tot > 0
        draws.extend((wt[good] @ numer.T) / tot[good, None])
    cross, within, means = obs.mean(1)
    v, w, m = np.array(draws).T
    return {
        **counts,
        "valid_resamples": len(v),
        "unrelated": ci(cross, v),
        "twins": ci(within, w),
        "mean": ci(means, m),
        "difference": ci(cross - within, v - w),
        "mean_difference": ci(means - within, m - w),
    }


def forecast(a, weights):
    x = a[:, 0, :, 3]
    y = a[:, 1, :, 3]
    start = a[:, 0, :, 0].mean(1)
    context = np.column_stack(
        [a[:, 0, 0, 1], (start - 65) / 10, (a[:, 1, :, 0].mean(1) - start) / 10]
    )
    g = np.arange(len(a))
    f = folds(g)
    groups = np.repeat(g, 2)
    design = np.column_stack(
        [np.repeat(context, 2, axis=0), x.ravel(), x[:, ::-1].ravel()]
    )

    def calculate(w):
        pred = shared_gap(x, y, context, f, w)
        for p, k in [(4, "own"), (5, "joint")]:
            hat = bootstrap_ridge(
                design[:, :p], y.ravel(), groups, f[groups], w[:, groups]
            )
            pred[k] = hat.reshape(len(w), len(a), 2)
        return {k: ((v - y) ** 2).mean(2) for k, v in pred.items()}

    estimates = calculate(np.ones((1, len(x))))
    obs = {k: np.mean(v) for k, v in estimates.items()}
    draws = {k: [] for k in obs}
    for chunk in np.array_split(weights, 20):
        err = calculate(chunk)
        for k in obs:
            draws[k].extend((err[k] * chunk).sum(1) / chunk.sum(1))

    def delta(z, c):
        return ci(gain(obs[z], obs[c]), gain(np.array(draws[z]), np.array(draws[c])))

    gains = {k: delta("both", k) for k in obs if k != "both"}
    return {
        "rmse": {k: float(np.sqrt(v)) for k, v in obs.items()},
        "gains": gains,
        "common_over_context": delta("no_gap", "context"),
        "passed": all(gains[k][1] > 0 for k in ("no_gap", "no_mean", "own", "joint")),
    }


def run(folder):
    if (
        sha256(Path(__file__).with_name("MATCH.md").read_bytes()).hexdigest()
        != "772f26db7b35f39c2604d51babedb342576fe4b7b5f1b154d6c50e269f9a35e2"
    ):
        raise ValueError("different plan")
    a = pairs(visit_rows(folder))
    assert len(a) == 62
    rng = np.random.default_rng(47313)
    w = samples(np.arange(len(a)), rng, 10000)
    out = {
        name: match(a, w, c, s, h)
        for name, c, s, h in [
            ("main", 3, False, False),
            ("close", 1, False, False),
            ("broad", 5, False, False),
            ("wave", 3, True, False),
            ("gap", 3, False, True),
        ]
    }
    direction = out["main"]["difference"][1] > 0 and all(
        r["difference"][0] > 0 for r in out.values() if "difference" in r
    )
    return {
        "comparisons": out,
        "direction": direction,
        "state": forecast(a, samples(np.arange(len(a)), rng, 1000)),
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
