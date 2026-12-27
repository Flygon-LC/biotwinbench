"""Can a measured link improve a held-out person's remaining trajectory?"""

import argparse
import json
from hashlib import sha256
from itertools import combinations, islice
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_metabolism import PENALTIES

from .audit import gain, mse
from .perturb import FILES, HERE, clean, curves, donors, verify

PLAN = "465969c2ffbec43c9fdf8cf2ea0bf8cb6304416815d75a2d704a78b1aa7ea821"
CONTROLS = ["repeat", "average", "common", "drift"]


def paths(x, y, excluded, flip=False):
    """Solve one ridge path for each distinct exclusion set in parallel."""
    n, _p = x.shape
    valid = np.isfinite(y)
    use = np.ones((len(excluded), n), bool)
    use[np.arange(len(excluded))[:, None], excluded] = False
    query = x[excluded].copy()
    if flip:
        query[:, :, -1] = 1 - query[:, :, -1]
    out = []
    for mask, col in zip(valid.T, y.T, strict=True):
        weights = (use & mask).astype(float)
        weights /= weights.sum(1, keepdims=True)
        mu = weights @ x
        offset = weights @ np.where(mask, col, 0)
        z = x[None, :, :] - mu[:, None, :]
        scale = np.sqrt((weights[:, :, None] * z * z).sum(1))
        scale[scale < 1e-10] = 1.0
        z /= scale[:, None, :]
        gram = z.transpose(0, 2, 1) @ (weights[:, :, None] * z)
        rhs = (
            z.transpose(0, 2, 1)
            @ (weights * np.where(mask, col - offset[:, None], 0))[:, :, None]
        )
        values, vec = np.linalg.eigh(gram)
        slopes = vec @ (
            (vec.transpose(0, 2, 1) @ rhs) / (values[:, :, None] + PENALTIES)
        )
        new = (query - mu[:, None, :]) / scale[:, None, :]
        out.append(offset[:, None, None] + new @ slopes)
    return np.stack(out, axis=2)


def nested(x, y, flipped, deletion):
    n = len(y)
    out = {}
    for count in range(1, 4 if deletion else 3):
        keys = list(combinations(range(n), count))
        block = paths(x, y, np.asarray(keys))
        if count == 1:
            wrong = paths(x, y, np.asarray(keys), True) if flipped else None
        for j, k in enumerate(keys):
            out[k] = block[j]

    def one(i, drop):
        key = tuple(sorted((i, *drop)))
        val = []
        for j in range(n):
            if j in key:
                continue
            pair = tuple(sorted((*key, j)))
            val.append(
                np.nanmean((out[pair][pair.index(j)] - y[j, :, None]) ** 2, axis=0)
            )
        return out[key][key.index(i)], np.mean(val, axis=0).argmin()

    pred = {}
    all_ = []
    for i in range(n):
        v, best = one(i, ())
        row = {"": v[:, best], "_01": v[:, 3], "_1": v[:, 4]}
        if wrong is not None:
            row["_wrong"] = wrong[i, 0, :, best]
        all_.append(row)
    pred = {k: np.array([r[k] for r in all_]) for k in all_[0]}
    costs = []
    if deletion:
        for j in range(n):
            e = []
            for i in range(n):
                if i == j:
                    continue
                a, b = one(i, (j,))
                e.append(mse(y[i], a[:, b]))
            costs.append(np.mean(e))
    return pred, np.array(costs)


def assignments(y, slow, observed):
    """Exact distribution of cross-validated stratum mean errors."""
    n = len(y)
    valid = np.isfinite(y).astype(float)
    a = np.nan_to_num(y)
    u = valid / valid.sum(1, keepdims=True)
    stats = np.hstack([valid, a, u, u * a, u * a * a])

    def cost(s):
        count, total, w, b, c = np.split(s, 5, axis=1)
        if (count < 2).any():
            raise ValueError("At least two per observed week required")
        return np.sum(
            (c * count**2 - 2 * total * b * count + total**2 * w) / (count - 1) ** 2,
            axis=1,
        )

    totals = stats.sum(0)
    true = stats[slow].sum(0, keepdims=True)
    np.testing.assert_allclose(
        (cost(true) + cost(totals - true))[0] / n, observed, atol=1e-12
    )
    subsets = combinations(range(n), slow.sum())
    num = den = 0
    while chunk := list(islice(subsets, 8192)):
        z = np.zeros((len(chunk), n))
        z[np.arange(len(chunk))[:, None], np.array(chunk)] = 1
        s = z @ stats
        risk = (cost(s) + cost(totals - s)) / n
        num += int((risk <= observed + 1e-14).sum())
        den += len(chunk)
    return {"total": den, "as_good": num, "fraction": num / den}


def measure(y, pred):
    n = len(y)
    weights = np.random.default_rng(347).multinomial(n, np.full(n, 1 / n), 10000)
    err = {k: v - y for k, v in pred.items()}

    def loss(k, center):
        v = err[k]
        return np.nanmean((v - center * np.nanmean(v, 0)) ** 2, axis=1)

    def compare(a, b):
        return {
            "gain": gain(a, b),
            "range": np.quantile(
                100 * (1 - (weights @ a) / (weights @ b)), [0.025, 0.975]
            ).tolist(),
            "deletion": 100 * (1 - ((a.sum() - a) / (b.sum() - b)).max()),
        }

    def contrast(k, b):
        return {
            "raw": compare(loss(k, 0), loss(b, 0)),
            "centered": compare(loss(k, 1), loss(b, 1)),
        }

    result = {"mse": {k: loss(k, 0).mean() for k in pred}}
    for base in ("own", "blood"):
        linked = base + "_flag"
        result[linked] = {
            k: contrast(linked, k)
            for k in [base, linked + "_wrong", base + "_log", "group", *CONTROLS]
        }
        result[base + "_log"] = contrast(base + "_log", base)
        for suffix in ("_01", "_1"):
            result[linked + suffix] = contrast(linked + suffix, base + suffix)
    for key in ("anchored", "fixed", "group"):
        result[key] = {
            k: contrast(key, k)
            for k in [*CONTROLS, "own", "blood", "own_flag", "blood_flag", "group"]
            if key != k
        }
    return result


def first(x, t, h, lag, main=True):
    good = (
        np.isfinite(t[:, :lag]).all(1)
        & np.isfinite(h[:, :lag]).all(1)
        & np.isfinite(t[:, lag:]).any(1)
    )
    x, t, h = x[good], t[good], h[good]
    n = len(x)
    y = t[:, lag:]
    slow = x[:, 1] <= np.log(26)
    a = curves(x, 1)["fixed"]
    pred = {
        "fixed": a[:, lag:],
        "anchored": a[:, lag:] + (t[:, lag - 1] - a[:, lag - 1])[:, None],
        "repeat": t[:, lag - 1, None],
        "average": (t[:, :lag].sum(1) / (lag + 1))[:, None],
    }
    for k in ("common", "drift", "group"):
        pred[k] = np.empty_like(y)
    for i in range(n):
        others = np.arange(n) != i
        pred["common"][i] = np.nanmean(y[others], 0)
        pred["group"][i] = np.nanmean(y[others & (slow == slow[i])], 0)
        pred["drift"][i] = (
            np.nanmean(y[others] - t[others, lag - 1, None], 0) + t[i, lag - 1]
        )
    own = np.c_[x[:, 0], t[:, :lag]]
    blood = np.c_[own, np.log(x[:, 2]), h[:, :lag]]
    costs = {}
    for key, z in [("own", own), ("blood", blood)]:
        for suffix, b in [
            ("", z),
            ("_log", np.c_[z, x[:, 1]]),
            ("_flag", np.c_[z, slow]),
        ]:
            fits, cost = nested(b, y, suffix == "_flag", main and suffix != "_log")
            pred.update({key + suffix + k: p for k, p in fits.items()})
            costs[key + suffix] = cost
    result = measure(y, pred)
    result["n"] = n
    if main:
        result["exact"] = assignments(y, slow, result["mse"]["group"])
        for k in ("own", "blood"):
            delta = 100 * (1 - costs[k + "_flag"] / costs[k])
            result[k + "_flag"]["refit"] = [delta.min(), delta.max()]
            result[k + "_pass"] = (
                min(delta) > 0
                and result[k + "_flag"][k]["raw"]["gain"] >= 5
                and all(
                    min(
                        result[k + "_flag"][k][m]["range"][0],
                        result[k + "_flag"][k][m]["deletion"],
                    )
                    > 0
                    for m in ["raw", "centered"]
                )
                and all(
                    result[k + "_flag"][ctrl]["raw"]["gain"] > 0
                    for ctrl in [k + "_flag_wrong", "group", *CONTROLS]
                )
            )
        result["pass"] = bool(result["own_pass"] and result["blood_pass"])
        result["simulator_pass"] = bool(
            result["pass"]
            and all(
                result["fixed"][ctrl]["raw"]["range"][0] > 0
                for ctrl in ["own_flag", "blood_flag"]
            )
        )
    return result


def run(folder, download=False):
    if sha256((HERE / "HISTORY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    directory = verify(folder, download, {"donation.xlsx": FILES["donation.xlsx"]})
    groups = donors(directory)
    result = {"plan": PLAN, "groups": {}}
    for group, (x, y, v) in groups.items():
        out = {}
        for lag in [1, 2]:
            stats = first(x, y, v[:, :, 3], lag)
            for j, name in enumerate(["Premier", "Tosoh", "Roche"]):
                # Use the same composite baseline covariate for all three tests.
                probe = first(x, v[:, :, j], v[:, :, 3], lag, False)
                stats[name] = {k: probe[k] for k in ("n", "own_flag", "blood_flag")}
            out[str(lag)] = stats
        result["groups"][group] = out
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "history.json"
    text = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    if args.check:
        if path.read_text() != text:
            raise SystemExit("History result changed")
        print("Early recovery checks match.")
    else:
        path.write_text(text)
