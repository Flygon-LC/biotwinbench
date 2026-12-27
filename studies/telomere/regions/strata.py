"""Follow-up intervals paired across overlapping subsets."""

import numpy as np

from .containers import weights


def interval(rows, err, axis):
    _, idx = np.unique(
        np.array([r.donors if axis == "donor" else r.groups for r in rows]),
        return_inverse=True,
    )
    idx = idx.reshape(len(rows), 2)
    n = idx.max() + 1
    strict = np.array([not r.z[:2].any() for r in rows])
    x = np.array(
        [
            [
                1.0,
                0.5 + 0.5 * np.sign(np.prod(r.observed)),
                0.5 + 0.5 * np.sign(np.prod(r.residual)),
                a,
                b,
            ]
            for r, (a, b) in zip(rows, err[:, :2], strict=True)
        ]
    )
    a = x * weights(rows)[:, None]
    columns = np.concatenate((a, a * strict[:, None], a * ~strict[:, None]), axis=1)
    rng = np.random.default_rng(24205)
    runs = [columns.sum(axis=0, keepdims=True)]
    for _ in range(100):
        counts = rng.multinomial(n, [1 / n] * n, size=100)
        runs.append(np.prod(counts[:, idx], axis=2) @ columns)

    def values(w):
        count, raw, calib, base, model = w.T
        return np.stack(
            [100 * raw / count, 100 * calib / count, 100 * (1 - model / base)]
        )

    all_rows, matched, remaining = map(values, np.split(np.vstack(runs), 3, axis=1))
    return {
        key: {
            metric: [v[0], *np.percentile(v[1:], [2.5, 97.5])]
            for v, metric in zip(arr, ("raw", "adjusted", "gain"), strict=True)
        }
        for key, arr in (
            ("all", all_rows),
            ("strict", matched),
            ("others", remaining),
            ("all_minus_strict", all_rows - matched),
            ("others_minus_strict", remaining - matched),
        )
    }
