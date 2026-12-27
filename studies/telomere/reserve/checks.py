"""Post-score checks. The primary comparison and decision remain unchanged."""

from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_reserve as model

from .sources import sturm

CHECKS = "40630ca71a200973facee6653a37ff3e157195ed2687b72dd4dec7b46cf93afb"
A = (0, -0.1, 0.1, -0.2, 0.2, -0.4, 0.4, -0.8, 0.8)


def compare(reference, new):
    n = len(new)
    draws = np.random.default_rng(8531).multinomial(n, np.full(n, 1 / n), size=10000)
    gains = 100 * (1 - (draws @ new) / (draws @ reference))
    return {
        "reference_mse": reference.mean(),
        "linked_mse": new.mean(),
        "gain_pct": 100 * (1 - new.mean() / reference.mean()),
        "interval_pct": np.quantile(gains, [0.025, 0.975]).tolist(),
        "improved": int((new < reference).sum()),
    }


def curves(train, test, column, fixed_b=None):
    """Fit the two capacity curves as separate minima on the same grid."""
    u, z = model.scale(train.x[:, -1], test.x[:, -1], train.w)
    v, r = model.scale(train.x[:, column], test.x[:, column], train.w)
    b, c, g = np.asarray(model.GRID).T[:, :, None]
    loss = []
    alpha = A if column != -1 else [0]
    for a in alpha:
        y = model.capacity(train.x[:, 2], u, (b, c * np.exp(a * v), g))
        loss.append(((y - train.y) ** 2) @ train.w)
    loss = np.vstack(loss)
    preds = []
    for beta in (0, fixed_b):
        values = loss if beta is None else np.where(b.T == beta, loss, np.inf)
        i, j = np.unravel_index(values.argmin(), values.shape)
        slope, cap, speed = model.GRID[j]
        preds.append(
            model.capacity(test.x[:, 2], z, (slope, cap * np.exp(alpha[i] * r), speed))
        )
    return np.stack(preds)


def adjusted(data, column=-1, fixed_b=None):
    ids = np.unique(data.donor)

    @cache
    def held(excluded):
        mask = np.isin(data.donor, excluded)
        p = curves(data.select(~mask), data.select(mask), column, fixed_b)
        sq = (p - data.y[mask]) ** 2
        return {
            k: sq[:, data.donor[mask] == k] @ data.select(data.donor == k).w
            for k in excluded
        }

    err = np.stack([held((k,))[k] for k in ids], axis=1)
    result = compare(*err)
    if column != -1:
        omitted = [
            compare_means(
                np.stack(
                    [held(tuple(sorted((k, i))))[k] for k in ids if k != i], axis=1
                )
            )
            for i in ids
        ]
        result["omission_range_pct"] = [min(omitted), max(omitted)]
    return result


def compare_means(errors):
    return 100 * (1 - errors[1].mean() / errors[0].mean())


def day30(data):
    residuals = []
    for train, test, _ in data.folds():
        single, points = [], []
        for s in np.unique(test.series):
            idx = test.series == s
            x = test.x[idx][0].copy()
            x[0], x[2] = 30, 30 * x[1]
            h = test.x[idx, 0]
            if h[-1] < 30:
                raise ValueError("Missing bracket")
            points.append(np.interp(30, np.r_[0, h], np.r_[0, test.y[idx]]))
            single.append(x)
        p, _ = model.predict(train, np.array(single), curves_only=True)
        residuals.append(
            [np.mean((p[k] - points) ** 2) for k in ("capacity", "reserve")]
        )
    return compare(*np.asarray(residuals).T)


def run(data, folder):
    if sha256(Path(__file__).with_name("CHECKS.md").read_bytes()).hexdigest() != CHECKS:
        raise ValueError("Check plan changed")
    out = {"plan": CHECKS}
    for key, d in data.items():
        other = next(s for k, s in data.items() if k != key)
        plain, linked = model.calibrate(d)
        transfer = adjusted(d, fixed_b=model.calibrate(other)[1][0])
        local = adjusted(d)
        transfer["vs_local_pct"] = 100 * (
            1 - transfer["linked_mse"] / local["linked_mse"]
        )
        out[key] = {
            "full_fits_b_c_g": [list(plain), list(linked)],
            "age": adjusted(d, 7),
            "initial_count": adjusted(d, 5),
            "day30": day30(d),
            "fixed_b": transfer,
            "local": local,
        }
    subset = sturm(Path(folder).expanduser() / "sturm.csv", ("Control_21",))
    out["control_21"] = {
        "donors": len(np.unique(subset.donor)),
        "forecasts": len(subset.y),
        **adjusted(subset),
    }
    return out
