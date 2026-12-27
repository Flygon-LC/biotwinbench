"""Exploratory refits under whole-chromosome omissions and assignment checks."""

import numpy as np

from biotwinbench.simulators import telomere_timing as m


def stability(inputs):
    structure, tracks, labels = inputs
    pooled = -np.mean([t[:, ::2] for t in tracks.values()], axis=0)
    near = -(tracks["Imr90"][:, 0:1] + tracks["Bj"][:, 0:1]) / 2
    geom = np.column_stack(
        [structure, np.mean([t[:, 1] for t in tracks.values()], axis=0)]
    )
    sets = {
        "near": near,
        "geometry": geom,
        "pooled": pooled,
        "all": np.column_stack([geom, pooled]),
    }
    out = {}
    history = labels[:2]
    test = labels[2]
    groups = np.arange(len(test)) // 2
    for k, features in sets.items():
        changes = []
        for g in np.unique(groups):
            keep = groups != g
            tx = features[keep]
            ty = history[:, keep]
            truth = m.relative(test[keep], test[keep])
            a = m.forecast(tx, ty, True)
            b = m.forecast(tx, ty, False)
            changes.append(
                float(1 - np.sum((a - truth) ** 2) / np.sum((b - truth) ** 2))
            )
        truth = m.relative(test, test)
        # Out-of-fold scores from the correct prior and its opposite-arm replacement.
        pred = m.forecast(features, history, True)
        flipped = m.forecast(features, history, True, exchange=True)
        increase = ((flipped - truth) ** 2 - (pred - truth) ** 2).reshape(-1, 2).sum(1)
        choices = np.arange(2 ** len(increase))[:, None] >> np.arange(len(increase)) & 1
        out[k] = {
            "min_refit": min(changes),
            "max_refit": max(changes),
            "correct_rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
            "wrong_rmse": float(np.sqrt(np.mean((flipped - truth) ** 2))),
            "swaps_as_good": int(((choices @ increase) <= 1e-12).sum()),
            "assignments": len(choices),
        }
    rows = []
    for i in range(0, len(test), 2):
        order = np.sign(labels[:, i + 1] - labels[:, i])
        rows.append(["p" if x > 0 else "q" if x < 0 else "tie" for x in order])
    return {"sensitivity": out, "earlier": rows, "separate": saturated(inputs)}


def saturated(inputs):
    """Exploratory controls that retain every cell line separately."""
    structure, tracks, labels = inputs
    columns = np.column_stack([a[:, ::2] for a in tracks.values()])
    x = np.column_stack(
        [structure, np.mean([a[:, 1] for a in tracks.values()], axis=0), columns]
    )
    target = m.relative(labels[-1], labels[-1])
    history = labels[:2]
    boot = np.random.default_rng(543).multinomial(17, np.ones(17) / 17, size=10000)
    out = {}
    for key, cov in [("tracks", columns), ("tracks_structure", x)]:
        predictions = [m.forecast(cov, history, flag) for flag in (False, True)]
        predictions.append(m.forecast(cov, history, True, balanced=True))
        errors = [((v - target) ** 2).reshape(-1, 2).mean(1) for v in predictions]
        a, b, c = errors
        out[key] = {
            "balanced_gain": float(1 - c.mean() / a.mean()),
            "balanced_interval": np.quantile(
                1 - boot @ c / (boot @ a), [0.025, 0.975]
            ).tolist(),
            "gain": float(1 - b.mean() / a.mean()),
            "interval": np.quantile(1 - boot @ b / (boot @ a), [0.025, 0.975]).tolist(),
            "rmse": [float(np.sqrt(e.mean())) for e in errors],
        }
    return out
