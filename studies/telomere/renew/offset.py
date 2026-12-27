"""Transfer with small disjoint calibration panels and equally budgeted alternatives."""

import json
import os
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_renew as model

from .evaluate import accuracy, gain, interval
from .sources import HERE, read

PLAN = "fea997edf0b42cfc01650ea982f1ac7120a95dc43be37ffe66d4c7915de8291d"


def design(d, i):
    x, z = d["x"][i, :3], d["z"][i]
    a = model.features(x, z)
    return {
        "raw": a["raw"],
        "rawSignal": a["rawSignal"],
        "flag": np.column_stack((x, z > 0)),
        "only": z[:, None],
        "quadratic": model.expand(x),
        "ranks": a["signal"],
    }


def imports(a, b, i, j, f):
    x, z = design(a, i), design(b, j)
    y = a["y"][i]
    pred = {k: model.predict(v, y, z[k], f[i]) for k, v in x.items()}
    pred["mean"] = np.full(len(j), y.mean())
    return pred


def loo(x, y, target):
    # Recompute scaling leaving one case out. One batch solve for all held-out cases.
    n, p = x.shape
    mu = (x.sum(0) - x) / (n - 1)
    my = (y.sum() - y) / (n - 1)
    u = x[None, :, :] - mu[:, None, :]
    u[np.arange(n), np.arange(n)] = 0
    sd = np.sqrt((u * u).sum(1) / (n - 1))
    sd[sd < 1e-10] = 1
    a = u / sd[:, None, :]
    cov = a.transpose(0, 2, 1) @ a / (n - 1)
    rhs = (a.transpose(0, 2, 1) @ (y - my[:, None])[:, :, None]) / (n - 1)
    beta = np.linalg.solve(
        cov[:, None, :, :] + model.PENALTIES[None, :, None, None] * np.eye(p),
        rhs[:, None, :, :],
    )
    fitted = (((x - mu) / sd)[:, None, None, :] @ beta)[:, :, 0, 0]
    best = (
        np.square(np.column_stack((fitted, np.zeros(n))) + my[:, None] - y[:, None])
        .sum(0)
        .argmin()
    )
    return model.ridge_path(x, y, target)[:, best]


def alternatives(d):
    x, z = d["x"], d["z"]
    a = model.features(x[:, :3], z)
    out = {
        "linear": a["raw"],
        "four": a["rawSignal"],
        "only": z[:, None],
        "presence": (z > 0).astype(float)[:, None],
        "rankBase": a["linear"],
        "rankFull": a["signal"],
    }
    if x.shape[1] > 3:
        out.update(allBase=x, allFull=np.column_stack((x, z)))
    return out


def experiment(x, y, pred, cal, test):
    errors = {}
    for k, v in pred.items():
        if k in ("rawSignal", "only", "raw", "flag", "quadratic"):
            err = model.recalibrate(v[test], v[cal] - y[cal]) - y[test]
            errors["import_" + k] = np.mean(err**2)
    for k, a in x.items():
        e = loo(a[cal], y[cal], a[test]) - y[test]
        errors[k] = np.mean(e**2)
    return errors


def summarize(rows):
    a = np.array([r["import_rawSignal"] for r in rows])
    out = {}
    for k in rows[0]:
        b = np.array([r[k] for r in rows])
        out[k] = {
            "mse": float(b.mean()),
            "change": interval(gain(a.mean(), b.mean()), gain(a, b)),
            "wins": float((a < b).mean()),
        }
    return out


def compare(a, b, seed):
    n, m = len(a["y"]), len(b["y"])
    rng = np.random.default_rng(seed + 400)
    f = model.partition(n, seed)
    p = imports(a, b, np.arange(n), np.arange(m), f)
    y = b["y"]
    x = alternatives(b)
    result = {
        "curve": {
            k: [model.expected_error(v - y, i) for i in range(41)] for k, v in p.items()
        }
    }
    series = {k: [] for k in p}
    order = {k: [] for k in ("raw", "flag", "rawSignal")}
    groups = {k: [] for k in ("ten", "thirty", "resampled")}
    for t in range(1001):
        if not t:
            i, j = np.arange(n), np.arange(m)
            q = p
        else:
            i, j = rng.integers(n, size=n), rng.integers(m, size=m)
            q = imports(a, b, i, j, f)
        for k, v in q.items():
            series[k].append(model.expected_error(v - y[j], 10))
            if k in order:
                order[k].append(accuracy(y[j], v))
        if not t:
            continue
        perm = rng.permutation(m)
        for size, key in [(10, "ten"), (30, "thirty")]:
            groups[key].append(experiment(x, y, p, perm[:size], perm[size:]))
        # Predictions in the original destination order, same bootstrap training indices.
        refit = imports(a, b, i, np.arange(m), f)
        perm = rng.permutation(m)
        test = rng.choice(perm[10:], m - 10, replace=True)
        groups["resampled"].append(experiment(x, y, refit, perm[:10], test))

    def diff(vals, scale=False):
        result = {}
        for k, v in vals.items():
            new = np.array(vals["rawSignal"])
            arr = gain(new, np.array(v)) if scale else new - v
            result[k] = interval(arr[0], arr[1:])
        return result

    result["order"] = {k: v[0] for k, v in order.items()}
    result["order_gain"] = diff(order)
    result["gain"] = diff(series, True)
    for k, v in groups.items():
        result[k] = summarize(v)
    return result


def run(folder, download=False):
    if sha256((HERE / "OFFSET.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Offset plan changed")
    data, _ = read(folder, download)
    results = {}
    for i, (a, b) in enumerate(
        [("spain", "uk"), ("uk", "spain"), ("spain", "germany"), ("uk", "germany")]
    ):
        results[a + "_" + b] = compare(data[a], data[b], 5720 + i)
    cll = [results[k] for k in ("spain_uk", "uk_spain")]
    signal = all(t["gain"][k][1] > 0 for k in ("raw", "quadratic") for t in cll)
    amount = all(t["gain"]["flag"][1] > 0 for t in cll)
    transport = all(
        t[v][k]["change"][1] > 0
        for v in ("ten", "resampled")
        for k in ("four", "only")
        for t in cll
    )
    return {
        "plan": PLAN,
        "tests": results,
        "cll": signal,
        "amount": amount,
        "advantage": transport,
    }


if __name__ == "__main__":
    print(json.dumps(run(os.environ["RENEW_DATA"]), indent=2, allow_nan=False))
