"""Evaluate held-out cell lines. Never write a prediction per line."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_culture as m

from .inputs import SIGS, read

PLAN = "3bf516d8d19e07a2a8d59ff3af1771686d963888e5ddb120fb62fdc3c15593f4"
HERE = Path(__file__).resolve().parent
TRANSFER = (1.820 + 2.177) / 2


def example(x, y, p, quadratic=False, seed=6101, counts=None):
    f = m.Splits.create(len(y), seed)
    base = m.predict(x, y, f, quadratic, counts)[0]
    extra, beta = m.predict(np.column_stack([x, p]), y, f, quadratic, counts)
    return m.gain(y, base, extra, counts), beta, base, extra


def checks(data, q):
    x, y, p = data["x"], data["y"], data["p"][:, 2]
    n = len(y)
    f = m.Splits.create(n)
    gain, beta, b, e = example(x, y, p, q)
    alone = np.delete(x, 1, axis=1)
    null = m.predict(alone, y, f, q)[0]
    no_load = m.predict(np.column_stack([alone, p]), y, f, q)[0]
    prior = m.predict(x, y, f, q, shift=p * TRANSFER)[0]
    constant = np.array([y[f.outer != k].mean() for k in f.outer])
    ab = abs(y - b)
    ae = abs(y - e)
    drop = 100 * (1 - ((ae**2).sum() - ae**2) / ((ab**2).sum() - ab**2))
    cases = {
        "baseline": b,
        "extended": e,
        "constant": constant,
        "prior": prior,
        "no_count": null,
        "fraction_only": no_load,
    }
    return {
        "gain": gain,
        "rmse": {k: float(np.mean((y - z) ** 2) ** 0.5) for k, z in cases.items()},
        "mae": {k: float(np.mean(abs(y - z))) for k, z in cases.items()},
        "count_gain": m.gain(y, null, b),
        "fraction_gain": m.gain(y, null, no_load),
        "both_gain": m.gain(y, null, e),
        "positive_slopes": int((beta > 0).sum()) if not q else None,
        "improved": int((ae < ab).sum()),
        "omission": [float(drop.min()), float(drop.max())],
        "pooled": example(x, data["pooled"], p, q)[0],
        "allele_check": example(x, y, data["strict"][:, 2], q)[0],
        "fixed_transfer": m.gain(y, b, prior),
        "whole_read": example(x[:, :-2], x[:, -2], p, q)[0],
        "signatures": {
            k: example(x, y, data["p"][:, j], q)[0] for j, k in enumerate(SIGS)
        },
        "seeds": [example(x, y, p, q, seed)[0] for seed in range(6102, 6122)],
    }


def permute(x, y, p):
    rng = np.random.default_rng(6181)
    bins = np.array_split(np.argsort(x[:, 1], kind="stable"), 5)
    null = []
    f = m.Splits.create(len(y))
    gain, _, b, _ = example(x, y, p)
    for _ in range(499):
        s = p.copy()
        for ids in bins:
            s[ids] = rng.permutation(p[ids])
        fit = m.predict(np.column_stack([x, s]), y, f)[0]
        null.append(m.gain(y, b, fit))
    return {
        "tail": float((1 + (np.array(null) >= gain).sum()) / 500),
        "range": np.percentile(null, [2.5, 97.5]).tolist(),
    }


def build(folder, download=False, progress=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    (d, window), counts = read(folder, download)
    x, y, p = d["x"], d["y"], d["p"][:, 2]
    n = len(y)
    res = {
        "plan": PLAN,
        "n": n,
        "window_n": len(window["y"]),
        "n_calls": counts[0],
        "discordant": counts[1],
    }
    for label, q in [("linear", False), ("quadratic", True)]:
        r = checks(d, q)
        r["window"] = example(window["x"], window["y"], window["p"][:, 2], q)[0]
        if progress:
            print(
                label,
                r["gain"],
                r["fixed_transfer"],
                r["positive_slopes"],
                r["window"],
                flush=True,
            )
        rng = np.random.default_rng(6173)
        draws = []
        for _ in range(500):
            w = np.bincount(rng.integers(n, size=n), minlength=n)
            draws.append(example(x, y, p, q, counts=w)[0])
        r["interval"] = np.percentile(draws, [2.5, 97.5]).tolist()
        res[label] = r
    res["permutation"] = permute(x, y, p)
    res["technical_flag"] = any(
        res[k]["whole_read"] >= res[k]["gain"] for k in ("linear", "quadratic")
    )
    res["passes"] = bool(
        all(
            r["gain"] >= 5
            and r["interval"][0] > 0
            and sum(s > 0 for s in r["seeds"]) >= 18
            and min(r["pooled"], r["allele_check"]) > 0
            and (res["window_n"] < 60 or r["window"] > 0)
            for r in (res["linear"], res["quadratic"])
        )
        and res["linear"]["positive_slopes"] == 5
        and res["permutation"]["tail"] < 0.05
    )
    return res


if __name__ == "__main__":
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
