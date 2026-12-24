"""Local-only exercise forecasts. Raw files live outside the repository."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

WAVES = {1999: "", 2001: "_B", 2003: "_C"}
SIGNALS = ("HR", "SY", "DI")
SETTINGS = ("full", "missing")
NAMES = ("own", "joint", "trees", "dynamic", "own_trees", "last")
TASKS = [mode + "_" + name for mode in SETTINGS for name in SIGNALS]


def load(folder, year):
    root = Path(folder).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use a private directory outside the repository")
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    hashes = {}

    def get(name):
        fn = f"{name}{WAVES[year]}.xpt"
        path = root / fn
        if not path.exists():
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{fn}"
            with urllib.request.urlopen(url, timeout=90) as r:
                raw = r.read()
            if not raw.startswith(b"HEADER RECORD"):
                raise ValueError(fn)
            with path.open("xb") as out:
                out.write(raw)
        hashes[fn] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_sas(path)

    demo = get("DEMO")[["SEQN", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU"]]
    d = get("CVX").merge(demo, validate="one_to_one", on="SEQN").sort_values("SEQN")
    demo_cols = ["RIDAGEYR", "RIAGENDR", "CVDS1S", "CVDS1G", "CVDS2S", "CVDS2G"]
    cluster = ["SDMVSTRA", "SDMVPSU"]
    signals = [
        "CVD" + period + name
        for period in ("W", "S1", "S2", "R1", "R2")
        for name in SIGNALS
    ]
    adults = d[d.RIDAGEYR.between(18, 49)]
    cases = adults[
        (adults.CVDS2TIM == 3) & (adults.CVDR1TIM == 1) & (adults.CVDR2TIM == 1)
    ]
    df = cases.dropna(subset=demo_cols + cluster + signals)
    data = df[signals].to_numpy().reshape(-1, 5, 3).copy()
    assert len(df) > 200 and np.isfinite(data).all()
    return (
        df[demo_cols].to_numpy(),
        data[:, :3],
        data[:, 3:],
        df[cluster].to_numpy().astype(int),
    ), {
        "files": hashes,
        "adults": len(adults),
        "timed": len(cases),
        "complete": len(df),
        "clusters": len(df.groupby(cluster)),
        "strata": df.SDMVSTRA.nunique(),
    }


def ridge(x, y, xt):
    """Penalize standardized inputs, leave intercept free."""
    m = x.mean(0)
    s = x.std(0)
    s[s < 1e-10] = 1
    z = (x - m) / s
    w = np.linalg.solve(
        z.T @ z + len(x) * 0.01 * np.eye(x.shape[1]), z.T @ (y - y.mean(0))
    )
    return y.mean(0) + ((xt - m) / s) @ w


def trees(x, y, xt):
    return np.column_stack(
        [
            HistGradientBoostingRegressor(
                max_iter=65,
                learning_rate=0.07,
                max_leaf_nodes=7,
                l2_regularization=3,
                min_samples_leaf=25,
                early_stopping=False,
                random_state=7,
            )
            .fit(x, r)
            .predict(xt)
            for r in y.T
        ]
    )


def features(demo, h, target, masked, own=False):
    ids = [target] if own else list(range(3))
    past = h[:, :, ids].copy()
    if masked:
        past[:, 1:, ids.index(target)] = h[:, 0, target, None]
    return np.column_stack((demo, past.reshape(len(h), -1))), past[:, -1]


def dynamic(x, start, y, xt, test_start):
    """Learn one state update shared by both minutes. Roll forward without true outcomes."""

    def state(a, s, k):
        return np.column_stack((a, s, np.full(len(s), k)))

    rows = np.vstack((state(x, start, 0), state(x, y[:, 0], 1)))
    delta = np.vstack((y[:, 0] - start, y[:, 1] - y[:, 0]))
    v = test_start.copy()
    out = []
    for k in range(2):
        v = v + ridge(rows, delta, state(xt, v, k))
        out.append(v)
    return np.stack(out, axis=1)


def forecast(train, inputs):
    demo, h, y, _ = train
    dt, ht = inputs
    cols = []
    for hidden in (False, True):
        for j in range(3):
            own, _ = features(demo, h, j, hidden, True)
            ot, _ = features(dt, ht, j, hidden, True)
            x, s = features(demo, h, j, hidden)
            xt, st = features(dt, ht, j, hidden)
            t = y[:, :, j]
            cols.append(
                np.stack(
                    [
                        ridge(own, t, ot),
                        ridge(x, t, xt),
                        trees(x, t, xt),
                        dynamic(x, s, y, xt, st)[:, :, j],
                        trees(own, t, ot),
                        np.repeat(st[:, j, None], 2, axis=1),
                    ],
                    axis=-1,
                )
            )
    return np.stack(cols, axis=1)


def errors(predictions, y):
    return predictions - np.tile(y.transpose(0, 2, 1), (1, 2, 1))[..., None]


def develop(train):
    g = np.unique(train[3], axis=0, return_inverse=True)[1]
    valid = np.empty((len(g), 6, 2, len(NAMES)))
    for fit, check in GroupKFold(5).split(g, groups=g):
        valid[check] = forecast(
            tuple(a[fit] for a in train), tuple(a[check] for a in train[:2])
        )
    e = errors(valid, train[2])
    cov = products(e)
    scaled = cov / cov[:, :, 0, 0, None, None]
    stack = []
    for a in scaled.mean(1)[:, :4, :4]:
        obj = minimize(
            lambda v, a=a: v @ a @ v,
            np.ones(4) / 4,
            method="SLSQP",
            bounds=[(0, 1)] * 4,
            constraints={"type": "eq", "fun": lambda v: v.sum() - 1},
            options={"ftol": 1e-12},
        )
        if not obj.success:
            raise ValueError(obj.message)
        stack.append(obj.x.tolist())
    return cov, stack


def products(e):
    return np.einsum("itsh,itsk->tshk", e, e) / len(e)


def prompt(cov, n):
    lines = []
    for task, c in zip(TASKS, cov):
        mse = c[:, range(4), range(4)]
        relative = (mse / mse[:, 0, None]).mean(0)
        pair = np.array(
            [
                (c[:, i, j] / np.sqrt(mse[:, i] * mse[:, j])).mean()
                for i in range(4)
                for j in range(i + 1, 4)
            ]
        )
        lines.append(task + " " + " ".join(f"{x:.4f}" for x in np.r_[relative, pair]))
    return (
        f"""Predict adult exercise recovery in two later survey cycles. Return ONLY a JSON array with six rows of four nonnegative integer weights (0..100 each, positive row sum). Rows will be normalized. No code, notes or prose.
Development: {n} adults aged 18-49 from one US survey. Predict heart rate HR and systolic SY and diastolic DI pressure at minutes 1 and 2 of recovery after treadmill stages. Each row mixes the same four trained forecasts at both horizons. Full uses warm-up and both exercise stages. Missing hides the target signal during BOTH exercise stages but keeps warm-up. All fits have age, sex, workload.
Columns: A ridge with target history alone, B ridge with all three histories, C boosted trees with all histories, D shared linear three-signal change update run twice. All refit on development people only.
5-fold development results by row: relative mean squared errors A B C D (lower better), then error correlations AB AC AD BC BD CD averaged over horizons.
"""
        + "\n".join(lines)
        + """
Maximize mean 100/(1+blend MSE/A MSE) over six rows, two horizons and two later samples, equally weighted. Aim for robust transfer. Output six rows in the order shown, e.g. each row looks like [25,25,25,25]."""
    )
