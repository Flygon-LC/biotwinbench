"""Transfer predictions of tumor telomere content across whole research projects."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_contrast import Content

from .ordering import HERE, N, write
from .sources import load


def gains(p, mse):
    z = dict(zip(p, mse, strict=True))
    g = {
        k: 100 * (1 - z["matched"] / z[k])
        for k in ("context", "age_pair", "alone", "no_flags", "histology", "copy")
    }
    g["interaction"] = 100 * (1 - z["interaction"] / z["quadratic"])
    return g


def detail(m, p, subset=None):
    e = m.errors(p, subset=subset)
    center, raw = np.mean(list(e.values()), axis=0)
    return {
        "projects": len(e),
        "gain": gains(p, center),
        "raw_gain": gains(p, raw),
        "mse": dict(zip(p, center, strict=True)),
        "raw": dict(zip(p, raw, strict=True)),
    }


def shuffled(m, p, sex, actual, rng):
    # The matched model is linear in the control. Recover its fixed slope by
    # shifting held-out controls only and verifying a second prediction.
    d = m.data
    age = d["basic"][:, 0]
    bins = []
    mask = np.zeros(len(age), bool)
    for s in m.test.values():
        mask[s] = True
        level = (
            np.floor(np.nan_to_num(age[s], nan=-100) / 10) * 2 + sex * d["basic"][s, 2]
        )
        bins.extend(s[level == k] for k in np.unique(level) if np.sum(level == k) > 1)
    side = int(d["side"][mask][0])
    changed = Content(dict(d, host=d["host"] + mask), side).predict(models=["matched"])[
        "matched"
    ]
    slope = changed - p["matched"]
    null = []
    for _ in range(999):
        x = d["host"].copy()
        for idx in bins:
            x[idx] = rng.permutation(x[idx])
        est = p["matched"] + slope * (x - d["host"])
        if not null:
            direct = Content(dict(d, host=x), side).predict(models=["matched"])[
                "matched"
            ]
            np.testing.assert_allclose(est, direct, atol=1e-10, rtol=0)
        ms = np.mean(
            list(m.errors({"matched": est, "context": p["context"]}).values()), axis=0
        )[0]
        null.append(100 * (1 - ms[0] / ms[1]))
    return {
        "eligible": sum(map(len, bins)),
        "bounds": np.percentile(null, [2.5, 97.5]),
        "mean": np.mean(null),
        "tail": (1 + sum(v >= actual - 1e-9 for v in null)) / 1000,
    }


def run(d, j):
    m = Content(d, j)
    p = m.predict()
    result = detail(m, p)
    groups = m.errors(p)
    result["test_n"] = sum(map(len, m.test.values()))
    result["project"] = {}
    for k, s in m.test.items():
        center, raw = groups[k]
        result["project"][k] = {
            "n": len(s),
            "gain": gains(p, center),
            "raw_gain": gains(p, raw),
            "r": {
                name: np.corrcoef(d["tumor"][s], p[name][s])[0, 1]
                if np.ptp(p[name][s]) > 1e-12
                else 0
                for name in p
                if name != "histology"
            },
        }
    result["omit"] = {}
    for h in np.unique(d["hist"]):
        result["omit"][h] = detail(m, p, d["hist"] != h)["gain"]
    result["purity"] = detail(m, p, d["basic"][:, 3] >= 0.7)
    good = np.isfinite(d["basic"][:, 0])
    complete = Content({k: v[good] for k, v in d.items()}, j)
    result["complete"] = detail(complete, complete.predict())
    result["penalties"] = {str(v): detail(m, m.predict(penalty=v)) for v in (0.01, 1.0)}
    rng = np.random.default_rng(904)
    results = []
    for _ in range(N):
        pred = m.predict(rng)
        e = m.errors(pred, rng)
        mse = np.mean(list(e.values()), axis=0)
        results.append([gains(pred, v) for v in mse])
    for i, k in enumerate(("bounds", "raw_bounds")):
        result[k] = {
            name: np.percentile([r[i][name] for r in results], [2.5, 97.5])
            for name in results[0][i]
        }
    result["shuffle"] = [
        shuffled(m, p, v, result["gain"]["context"], rng) for v in (False, True)
    ]
    print(
        j,
        result["gain"],
        result["bounds"]["context"],
        result["raw_gain"]["context"],
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    data = load(args.folder, args.download)
    out = {
        "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "bootstrap": N,
        "forward": run(data, 1),
        "reverse": run(data, 0),
    }
    write(out, "results.json", args.check)
