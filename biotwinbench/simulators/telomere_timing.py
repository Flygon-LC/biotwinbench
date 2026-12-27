"""Cross-study ordinal forecasts of chromosome-end replication timing."""

import numpy as np

GRID = np.array([0.001, 0.01, 0.1, 1, 10, 100])


def relative(v, reference):
    return ((v[:, None] > reference) + 0.5 * (v[:, None] == reference)).mean(1)


def design(x, y, train, test, prior, validation):
    ranks = np.array([relative(row, row[train]) for row in y])
    train_x = x[train]
    test_x = x[test]
    response = ranks[:, train].mean(0)
    if prior:
        train_x = np.column_stack(
            [np.tile(train_x, (2, 1)), ranks[::-1, train].ravel()]
        )
        response = ranks[:, train].ravel()
        if validation:
            test_x = np.column_stack(
                [np.tile(test_x, (2, 1)), ranks[::-1, test].ravel()]
            )
        else:
            test_x = np.column_stack([test_x, ranks[:, test].mean(0)])
    target = ranks[:, test].ravel() if prior else ranks[:, test].mean(0)
    return train_x, response, test_x, target


def grid(x, y, t, balanced=False):
    sd = x.std(0)
    sd[sd < 1e-9] = 1
    t = (t - x.mean(0)) / sd
    x = (x - x.mean(0)) / sd
    if balanced:
        scale = np.sqrt(x.shape[1] - 1)
        x[:, -1] *= scale
        t[:, -1] *= scale
    gram = x.T @ x / len(y)
    mats = gram + np.eye(x.shape[1]) * GRID[:, None, None]
    betas = np.linalg.solve(mats, (x.T @ (y - y.mean()) / len(y))[:, None])
    return (t @ betas[:, :, 0].T) + y.mean()


def forecast(features, history, prior=False, exchange=False, balanced=False):
    groups = np.arange(features.shape[0]) // 2
    pred = np.zeros(len(groups))
    for i in np.unique(groups):
        keep = groups != i
        loss = np.zeros(len(GRID))
        for j in np.unique(groups[keep]):
            x, y, t, target = design(
                features, history, keep & (groups != j), groups == j, prior, True
            )
            loss += ((grid(x, y, t, balanced) - target[:, None]) ** 2).mean(0)
        x, y, t, _ = design(features, history, keep, ~keep, prior, False)
        if exchange:
            if not prior:
                raise ValueError("Exchanging ends requires a timing prior")
            t[:, -1] = t[::-1, -1].copy()
        pred[~keep] = grid(x, y, t, balanced)[:, loss.argmin()]
    return pred


def predictions(structure, tracks, history):
    fibro = -(tracks["Imr90"] + tracks["Bj"])[:, ::2] / 2
    other = -np.mean(
        [t[:, 0] for k, t in tracks.items() if k not in {"Imr90", "Bj"}], axis=0
    )
    coverage = np.mean([t[:, 1] for t in tracks.values()], axis=0)
    base = np.column_stack([structure, coverage])
    near = fibro[:, 0]
    opposite = near.reshape(-1, 2)[:, ::-1].ravel()
    models = {
        "structure": base,
        "linked": np.column_stack([base, near]),
        "opposite": np.column_stack([base, opposite]),
        "far": np.column_stack([base, fibro[:, 3]]),
        "others": np.column_stack([base, other]),
        "joint": np.column_stack([base, other, near]),
    }
    out = {
        "equal": np.full(len(near), 0.5),
        "copy": np.mean([relative(r, r) for r in history], axis=0),
    }
    for k, x in models.items():
        out[k] = forecast(x, history)
    for k, x in [
        ("prior", base[:, :0]),
        ("prior_structure", base),
        ("prior_linked", models["linked"]),
    ]:
        out[k] = forecast(x, history, True)
    for j in range(4):
        out["band" + str(j)] = forecast(fibro[:, j : j + 1], history)
    for k, x in tracks.items():
        out[k] = forecast(-x[:, :1], history)
    return out
