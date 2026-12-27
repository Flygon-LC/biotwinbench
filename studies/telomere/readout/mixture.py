"""Test an early, mean-preserving adjustment for estimated saliva composition."""

import io
import warnings

import numpy as np

from .assay import gain, limits

PLAN = "aca2710ff4d98564c07a571ccfc10f413ae572d86ecf68312724aec02c619005"


def load(blob):
    from openpyxl import load_workbook

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        book = load_workbook(io.BytesIO(blob), read_only=True, data_only=True)
    try:
        sheet = book.active
        sheet.reset_dimensions()
        rows = sheet.iter_rows(max_col=44, values_only=True)
        header = next(rows)
        keys = [
            *(f"aTL_T{i}" for i in (0, 6, 36)),
            *(f"CellType{i}_T{j}" for j in (0, 6) for i in range(1, 8)),
            "PC_mat_age_T0",
            "GA_Days_T0",
            "PC_BMI_T0",
            "hmu_numillness_T0",
            "hmu_numillness_T6",
        ]
        take = [header.index(k) for k in keys]
        x = np.array(
            [
                [r[i] if isinstance(r[i], int | float) else np.nan for i in take]
                for r in rows
            ]
        )
    finally:
        book.close()
    eligible = x[(x[:, :3] > 0).all(1) & np.isfinite(x[:, :17]).all(1)]
    if len(eligible) != 32 or not np.isfinite(eligible).all():
        raise ValueError("Unexpected BEE sample")
    cells = eligible[:, 3:17].reshape(-1, 2, 7)
    sums = cells.sum(-1)
    if cells.min() < -1e-10 or np.max(abs(sums - 1)) > 0.04:
        raise ValueError("Unexpected composition")
    cells = cells.clip(0)
    return (
        np.log(eligible[:, :3]),
        eligible[:, 17:],
        cells / cells.sum(-1, keepdims=True),
        np.max(abs(sums - 1)),
    )


def ridge(x, y, weight, penalty):
    """Batched predictions for all rows using one fit per held-out person."""
    mx = np.average(x, axis=-2, weights=np.broadcast_to(weight[..., None], x.shape))[
        ..., None, :
    ]
    my = np.average(y, axis=-1, weights=weight)[..., None]
    z = x - mx
    sd = np.sqrt(((z**2) * weight[..., None]).sum(-2) / weight.sum(-1, keepdims=True))
    z = z / np.where(sd < 1e-10, 1.0, sd)[..., None, :]
    left = (z * weight[..., None]).swapaxes(-1, -2)
    beta = np.linalg.solve(
        left @ z + penalty * np.eye(z.shape[-1]), left @ (y - my)[..., None]
    )
    return my + (z @ beta)[..., 0]


def fits(logs, cov, cells, count, penalty, only=False):
    n = len(logs)
    train = (1.0 - np.eye(n)) * count[..., None, :]
    if train.sum(-1).min() <= 0:
        raise ValueError("At least two different rows needed")

    def folds(x):
        return np.broadcast_to(x[..., None, :, :], (*train.shape, x.shape[-1]))

    delta = folds(cells[..., 1, :] - cells[..., 0, :])
    readings = folds(logs[:, :2])
    correction = ridge(delta, readings[..., 1] - readings[..., 0], train, penalty)
    shift = correction[..., None] * np.array([0.5, -0.5])
    signals = {"adjusted": readings + shift}
    if not only:
        signals.update(
            {
                "plain": readings,
                "reversed": readings - shift,
                "mean": readings.mean(-1, keepdims=True),
                "free": np.concatenate((readings, delta), axis=-1),
                "levels": np.concatenate(
                    (readings, folds(cells.reshape(*cells.shape[:-2], 14))), axis=-1
                ),
            }
        )
    held = {}
    for key, v in signals.items():
        x = np.concatenate((folds(cov), v), axis=-1)
        pred = ridge(x, np.broadcast_to(logs[:, 2], train.shape), train, penalty)
        held[key] = np.diagonal(pred, axis1=-2, axis2=-1)
    return held


def loss(logs, cov, cells, count, penalty, only=False):
    p = fits(logs, cov, cells, count, penalty, only)
    return {
        k: np.average((v - logs[:, 2]) ** 2, weights=count, axis=-1)
        for k, v in p.items()
    }


def evaluate(blob):
    logs, cov, cells, closure = load(blob)
    rng = np.random.default_rng(754)
    n = len(logs)
    series = {}
    for strength in [1, 10, 100]:
        series[str(strength)] = loss(logs, cov, cells, np.ones(n), strength)
    mse = series["10"]
    counts = rng.multinomial(n, np.ones(n) / n, size=1000)
    pieces = [loss(logs, cov, cells, c, 10) for c in np.array_split(counts, 50)]
    draws = {k: np.concatenate([entry[k] for entry in pieces]) for k in mse}
    shuffle = np.array([rng.permutation(n) for _ in range(499)])
    errors = np.concatenate(
        [
            loss(logs, cov, cells[order], np.ones(order.shape), 10, True)["adjusted"]
            for order in np.array_split(shuffle, 25)
        ]
    )
    better = int((errors <= mse["adjusted"]).sum())
    intervals = {k: limits(gain(draws["adjusted"], draws[k])) for k in mse}
    return {
        "plan": PLAN,
        "n": n,
        "max_departure": closure,
        "mse": series,
        "gain": {k: gain(mse["adjusted"], v) for k, v in mse.items()},
        "intervals": intervals,
        "shuffled_as_good": better,
        "shuffled_total": len(shuffle),
        "passed": bool(
            min(intervals["plain"][0], intervals["free"][0]) > 0
            and better <= 0.05 * len(shuffle)
        ),
    }
