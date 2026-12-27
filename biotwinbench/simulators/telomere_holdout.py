"""Person-level forecasts and checks for repeated measurements with shared labels."""

import numpy as np


def metrics(y, prediction):
    residual = y - prediction
    return {
        "r2": 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean())),
        "rmse": np.sqrt(np.mean(residual**2)),
        "mae": np.mean(abs(residual)),
    }


def training_mean(y):
    return (y.sum() - y) / (len(y) - 1)


def profile(spots):
    return np.column_stack(
        [
            spots.mean(-1),
            spots.std(-1),
            np.quantile(spots, np.arange(1, 10) / 10, axis=-1).T,
        ]
    )


def nested(x, y):
    """Exact inner and outer subject holdouts. Scale and fit each training set separately."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    if (
        x.ndim != 2
        or len(x) != n
        or n < 4
        or y.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid study matrix")
    outer = np.arange(n)
    train = np.stack([np.delete(outer, i) for i in outer])
    keep = np.stack([np.delete(np.arange(n - 1), i) for i in range(n - 1)])

    def fits(index, test):
        a, b = x[index], y[index]
        mean = a.mean(1, keepdims=True)
        sd = a.std(1, keepdims=True)
        sd[sd < 1e-12] = 1
        z = (a - mean) / sd
        row = ((x[test, None, :] - mean) / sd)[:, 0, :]
        # Dual ridge system batched over splits and grid.
        m = index.shape[1]
        gram = z @ z.transpose(0, 2, 1)
        penalty = np.array([0.01, 0.1, 1.0, 10.0, 100.0])[:, None, None] * np.eye(m) * m
        coef = np.linalg.solve(
            gram[:, None] + penalty, (b - b.mean(1, keepdims=True))[:, None, :, None]
        )
        cross = z @ row[:, :, None]
        return b.mean(1, keepdims=True) + (cross[:, None, :, 0] * coef[:, :, :, 0]).sum(
            -1
        )

    inner = fits(train[:, keep].reshape(-1, n - 2), train.ravel()).reshape(n, n - 1, -1)
    best = np.argmin(np.mean((inner - y[train, None]) ** 2, axis=1), axis=1)
    return fits(train, outer)[outer, best]


def forecasts(rest, challenge, y):
    return {
        "mean": training_mean(y),
        "carry": rest[:, 0],
        "level": nested(rest[:, :1], y),
        "resting": nested(rest, y),
        "challenge": nested(challenge, y),
        "paired": nested(np.column_stack([rest, challenge - rest]), y),
    }


def spot_weights(spots, test, grouped=False, rounded=False):
    """Map person targets to mean spot predictions by value only. IDs define splits and aggregation."""
    n = len(spots)
    keys = np.rint(spots) if rounded else spots
    _, ix = np.unique(keys.ravel(), return_inverse=True)
    ix = ix.reshape(keys.shape)
    counts = np.array(
        [
            np.bincount(r[~mask], minlength=int(ix.max()) + 1)
            for r, mask in zip(ix, test, strict=True)
        ]
    )
    weights = []
    hits = []
    for i in range(n):
        lookup = counts[:, ix[i][test[i]]].astype(float)
        if grouped:
            lookup[i] = 0
        miss = lookup.sum(axis=0) == 0
        hits.append(1 - miss.mean())
        lookup[:, miss] = 1
        if grouped:
            lookup[i] = 0
        weights.append((lookup / lookup.sum(axis=0)).mean(axis=1))
    return np.array(weights), np.mean(hits)


def boosted(spots, test, y, grouped=False):
    """New single-threaded exact trees using the two early inputs only."""
    import xgboost as xgb

    who, condition, _ = np.indices(spots.shape)
    data = np.stack([spots, condition], axis=-1)
    config = {
        "objective": "reg:squarederror",
        "eta": 0.2,
        "max_depth": 7,
        "tree_method": "exact",
        "seed": 1,
        "nthread": 1,
        "base_score": 0.5,
    }

    def fit(train, valid):
        model = xgb.train(
            config,
            xgb.DMatrix(data[train], label=y[who[train]], nthread=1),
            num_boost_round=200,
        )
        return model.inplace_predict(data[valid]).astype(float)

    if grouped:
        return np.array(
            [fit((~test) & (who != i), test & (who == i)).mean() for i in range(len(y))]
        )
    values = fit(~test, test)
    return np.bincount(who[test], weights=values) / np.bincount(who[test])
