"""Restore and check both transfers. Only the public source is downloaded."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_hematology import (
    assignments,
    readout,
    stats,
    trees,
)

from .sources import LABELS, RATES, load, panel

HERE = Path(__file__).parent


def tidy(o):
    if isinstance(o, dict):
        return {str(k): tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [tidy(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 7)
    if isinstance(o, np.integer):
        return int(o)
    return o


def models(m, n):
    rates = RATES[:n]
    out = {
        k: readout(m, k, rates)
        for k in ("external", "ridge", "shared", "ols", "sex", "fitted", "mean")
    }
    out.update(
        bulk=readout(m, "ols", cols=[0]), bulkRate=readout(m, "external", rates, [0])
    )
    for i in range(n):
        out["drop" + LABELS[i]] = readout(
            m, "external", rates, [j for j in range(n) if j != i]
        )
        if i > 0:
            out["with" + LABELS[i]] = readout(m, "ridge", cols=[0, i])
    return out


def gain(x, y):
    return 100 * (1 - x / y)


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def bootstrap(rng, z, n):
    return rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=n)


def comparison(train, test, n):
    tr, ts = panel(train, n), panel(test, n)
    m, t = stats(tr), stats(ts)
    fits = models(m, n)
    z, sex = ts
    pred = {k: m.predict(v, z[:, 1:], sex) for k, v in fits.items()}
    pred["tree"] = trees(tr, ts)
    loss = {k: (y - z[:, 0]) ** 2 for k, y in pred.items()}
    e = {k: v.mean() for k, v in loss.items()}
    for k, v in fits.items():
        np.testing.assert_allclose(t.errors(v), e[k], atol=1e-7)
    summary = {
        k: {
            "rmse": np.sqrt(v),
            "bias": (pred[k] - z[:, 0]).mean(),
            "gain": gain(e["external"], v),
        }
        for k, v in e.items()
    }
    details = {"n": len(z), "train": len(tr[0]), "scores": summary}
    rng = np.random.default_rng(49280)
    W = bootstrap(rng, z, 2000)
    T = stats(ts, W)
    M = stats(tr, bootstrap(rng, tr[0], 2000))
    b = {k: T.errors(v) for k, v in models(M, n).items()}
    for k, v in b.items():
        summary[k]["refit"] = ci(gain(b["external"], v))
    summary["tree"]["fixed"] = ci(gain(W @ loss["external"], W @ loss["tree"]))
    details["jointOverBulk"] = [
        gain(e["ridge"], e["bulk"]),
        *ci(gain(b["ridge"], b["bulk"])),
    ]
    if n != 4:
        return details
    perms = t.errors(assignments(m, RATES[:n]))
    details["assignment"] = {
        "rank": int(1 + np.sum(perms < perms[0] - 1e-9)),
        "rmse": np.sqrt(perms),
    }
    details["bands"] = {}
    for lo, hi in [(18, 40), (40, 60), (60, 82)]:
        sel = (z[:, 0] >= lo) & (z[:, 0] < hi)
        details["bands"][lo] = {
            "n": sel.sum(),
            "scores": {
                k: [np.sqrt(loss[k][sel].mean()), (pred[k][sel] - z[sel, 0]).mean()]
                for k in ["bulk", "external", "ridge"]
            },
        }
    ids = np.tile(np.arange(len(z)), (999, 1))
    for s in [0, 1]:
        i = np.flatnonzero(sex == s)
        for group in np.array_split(i[z[i, 1].argsort(kind="stable")], 4):
            ids[:, group] = rng.permuted(ids[:, group], axis=1)
    vec, intercept = fits["external"]
    dif = intercept[sex] - z[:, 0] - z[:, 1] * vec[1] - (z[:, 2:] @ vec[2:])[ids]
    shuffled = (dif**2).mean(1)
    details["shuffle"] = {
        "beaten": np.sum(shuffled > e["external"]),
        "medianRMSE": np.sqrt(np.median(shuffled)),
    }
    return details


def outside(data):
    z, _ = panel(data)
    y = z[:, 0] - z[:, 0].mean()
    rate = y @ z[:, 1:] / (y @ y)
    target = RATES[:4]
    import itertools

    err = np.mean((np.array(list(itertools.permutations(rate))) - target) ** 2, axis=1)
    return {
        "fitted": rate * 1000,
        "rank": int(1 + (err < err[0] - 1e-16).sum()),
        "rmse": np.sqrt(err[0]) * 1000,
        "sharedRMSE": np.sqrt(np.mean((rate.mean() - target) ** 2)) * 1000,
    }


def run(folder, download):
    sets = load(folder, download)
    out = {
        "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "external": 1000 * RATES,
    }
    for name, data in sets.items():
        other = sets["fresh" if name == "frozen" else "frozen"]
        out[name] = {
            "total": len(data[0]),
            "adult": int(((data[0][:, 0] >= 18) & (data[0][:, 0] <= 81.4)).sum()),
            "toDutch": outside(data),
            "primary": comparison(other, data, 4),
            "granulocyte": comparison(other, data, 5),
            "all": comparison(other, data, 6),
        }
    return tidy(out)


def main(run, name):
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if os.name == "posix":
        os.umask(0o077)
    if a.folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("use an outside cache")
    computed = json.dumps(run(a.folder, a.download), indent=2, allow_nan=False)
    if a.check:
        if computed != (HERE / name).read_text().strip():
            raise ValueError("aggregate mismatch")
        print("Matched", name)
    else:
        print(computed)


if __name__ == "__main__":
    main(run, "results.json")
