"""Retune every background regression for each fixed coefficient."""

import json
from hashlib import sha256

import numpy as np

from .limit import HERE, m, read_all

PLAN = "6441f334f68df43e12368019e47a52306d9bb95c9acd63c274b219e5947dd6c4"
BETAS = np.array([0.0, 1.82, 2.177, 0.2])


def estimates(x, y, p, f, w):
    # Linear smoother applied simultaneously to all offset outcomes.
    target = y[:, None] - p[:, None] * BETAS

    def fits(train, test):
        z = x[train]
        v = target[train]
        prob = w[train] / w[train].sum()
        mu = prob @ z
        sd = np.sqrt(prob @ ((z - mu) ** 2))
        numeric = np.divide(x - mu, sd, out=np.zeros_like(x), where=sd > 1e-10)
        a = numeric[train]
        b = prob @ v
        gram = a.T @ (prob[:, None] * a)
        rhs = a.T @ (prob[:, None] * (v - b))
        lhs = gram[None, :, :] + m.PENALTIES[:, None, None] * np.eye(a.shape[1])
        coef = np.linalg.solve(lhs, np.broadcast_to(rhs, (len(lhs), *rhs.shape)))
        return np.concatenate(
            [np.broadcast_to(b, (1, test.sum(), len(b))), b + numeric[test] @ coef]
        )

    errors = np.zeros((len(y), 1 + len(BETAS)))
    for j in range(5):
        test = f.outer == j
        loss = np.zeros((1 + len(m.PENALTIES), len(BETAS)))
        for k in range(5):
            held = f.inner[j] == k
            err = fits(~test & ~held, held) - target[held]
            loss += np.einsum("kij,i->kj", err**2, w[held])
        e = fits(~test, test) - target[test]
        errors[test, :-1] = e[loss.argmin(0), :, np.arange(len(BETAS))].T
        errors[test, -1] = e[0, :, 0]
    return errors


def metrics(x, y, p, f, w):
    err = estimates(x, y, p, f, w)
    mse = w @ (err * err)
    mae = w @ np.abs(err)
    return 100 * (
        np.array(
            [
                mse[1:-1] / mse[0],
                mae[1:-1] / mae[0],
                mse[1:-1] / mse[-1],
                mae[1:-1] / mae[-1],
            ]
        )
        - 1
    )


def assess(x, y, p, progress):
    f = m.Splits.create(len(y))
    ones = np.ones(len(y))
    e = estimates(x, y, p, f, ones)
    for i, t in enumerate(BETAS):
        pred = m.predict(x, y, f, shift=t * p)[0]
        np.testing.assert_allclose(pred - y, e[:, i], atol=1e-8)
    point = metrics(x, y, p, f, ones)
    rng = np.random.default_rng(61001)
    boot = np.array(
        [
            metrics(
                x,
                y,
                p,
                f,
                np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y)),
            )
            for _ in range(1000)
        ]
    )
    omit = []
    for j in range(len(y)):
        keep = np.arange(len(y)) != j
        g = m.Splits(f.outer[keep], f.inner[:, keep])
        omit.append(metrics(x[keep], y[keep], p[keep], g, ones[keep])[0])
    seeds = [
        metrics(x, y, p, m.Splits.create(len(y), k), ones)[0] for k in range(6102, 6122)
    ]
    out = {}
    for i, t in enumerate(BETAS[1:]):
        r = {}
        for j, k in enumerate(
            ("squared", "absolute", "constant_squared", "constant_absolute")
        ):
            r[k] = [
                float(point[j, i]),
                *np.percentile(boot[:, j, i], [2.5, 97.5]).tolist(),
            ]
        if i < 2:
            r["lower"] = float(np.percentile(boot[:, 0, i], 2.5 / 6))
        r["omit"] = np.percentile(omit, [0, 100], axis=0)[:, i].tolist()
        r["seeds"] = np.percentile(seeds, [0, 100], axis=0)[:, i].tolist()
        out[str(t)] = r
        if progress:
            print(t, r["squared"], r.get("lower"), r["omit"], flush=True)
    return out


def build(folder, download=False, progress=False):
    if sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data, _, _ = read_all(folder, download)
    x, y, p = data["family"]
    out = {
        "plan": PLAN,
        "family": metrics(x, y, p, m.Splits.create(len(y)), np.ones(len(y))).tolist(),
    }
    for key in ("primary", "window", "assembly"):
        out[key] = assess(*data[key], progress)
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
