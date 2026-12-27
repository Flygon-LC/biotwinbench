"""Reproduce the aggregate junction study from three checked public files."""

import argparse
import json
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_fusions import (
    auc,
    exchange,
    fit,
    folds,
    match,
    source_rank,
)
from studies.telomere.fusions.source import read

ROOT = Path(__file__).resolve().parent
if not (ROOT / "PLAN.md").exists():
    ROOT = ROOT / "studies/telomere/fusions"
LOCK = "664c4f51dbe4889b1ff9d20b2a3f0d427384d2ef4eec8682e0f6a6a61dc31ce8"


def ci(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def uncertainty(d, rng):
    return {
        "gain": d.mean(),
        "interval": ci(d[rng.integers(len(d), size=(4000, len(d)))].mean(1)),
    }


def context(t):
    return [
        t[18],
        t[2],
        t[14],
        np.log(t[1]),
        t[3],
        t[22] == "ATRX_DAXX_trunc",
        t[22] == "ATRX_DAXX_non_trunc",
        t[21] is not None,
    ]


def rates(r):
    return np.log1p(100 * np.array([r[5], r[6], r[7]]))


def assay_design(data):
    x = np.array([context(t) for t, r, y in data])
    strong = np.column_stack(
        [
            x,
            np.array(
                [
                    [float(v) if type(v) in (float, int) else np.nan for v in r[18:27]]
                    for t, r, y in data
                ]
            ),
            np.log1p([r[13:15] for t, r, y in data]),
        ]
    )
    z = np.array([rates(t) for t, r, y in data])
    return (
        {
            "content": x,
            "strong": strong,
            "directions": z[:, :2],
            "total": np.column_stack([strong, z[:, 2]]),
            "full": np.column_stack([strong, z[:, :2]]),
        },
        np.array([y for t, r, y in data]),
        np.array([t[11] for t, r, y in data]),
    )


def assay(data, rng):
    design, y, g = assay_design(data)

    def pred(k, i, j):
        return expit(fit(design[k][i], y[i], design[k][j]))

    out = {}
    for h in sorted(set(g)):
        a, b = np.flatnonzero(g != h), np.flatnonzero(g == h)
        p = {k: pred(k, a, b) for k in design}
        m = {
            k: {"auc": auc(y[b], v), "brier": ((y[b] - v) ** 2).mean()}
            for k, v in p.items()
        }
        pairs = match(g[b], p["strong"])
        q = design["full"][b].copy()
        q[pairs.ravel(), -2:] = q[pairs[:, ::-1].ravel(), -2:]
        prob = expit(fit(design["full"][a], y[a], q))
        delta = uncertainty((y[b] - p["strong"]) ** 2 - (y[b] - p["full"]) ** 2, rng)
        delta["swap_p"] = exchange(y[b], p["full"], prob, pairs, rng)
        gains = []
        for _ in range(2000):
            i, j = rng.choice(a, len(a)), rng.choice(b, len(b))
            if len(set(y[i])) == 1:
                continue
            gains.append(
                (
                    (y[j] - pred("strong", i, j)) ** 2
                    - (y[j] - pred("full", i, j)) ** 2
                ).mean()
            )
        delta["refit_ci"] = ci(gains)
        delta["draws"] = len(gains)
        delta["pass"] = bool(
            all(
                m["full"]["brier"] < m[k]["brier"] and m["full"]["auc"] >= m[k]["auc"]
                for k in ("content", "strong")
            )
            and min(delta["interval"][0], delta["refit_ci"][0]) > 0
            and delta["swap_p"] < 0.05
        )
        out[h] = {
            "n": len(b),
            "positive": int(y[b].sum()),
            "models": m,
            "full_over_strong": delta,
        }
    return out


def pair_design(data, negative):
    g = np.array([t[11] for t, b in data])
    meta = np.array(
        [
            context(t)
            + [
                t[15] if isinstance(t[15], (float, int)) else np.nan,
                t[13] == "male",
                np.log(b[1]),
            ]
            + ([] if negative else [b[3]])
            for t, b in data
        ]
    )
    x = np.column_stack([meta, g[:, None] == np.unique(g)])
    z = np.array([rates(t) for t, b in data])
    y = np.array([b[3] if negative else rates(b)[2] for t, b in data])
    return x, z, y, g


def paired(data, rng):
    split = folds([t[11] for t, b in data], rng)
    o = {}
    for negative in (False, True):
        x, z, y, g = pair_design(data, negative)
        full = np.column_stack([x, z])
        p, q, s = np.zeros((3, len(y)))
        pairs = []
        for fold in range(5):
            i, j = np.flatnonzero(split != fold), np.flatnonzero(split == fold)
            p[j] = fit(x[i], y[i], x[j], False)
            q[j] = fit(full[i], y[i], full[j], False)
            m = j[match(g[j], p[j])]
            pairs.append(m)
            v = full.copy()
            v[m.ravel(), -3:] = v[m[:, ::-1].ravel(), -3:]
            s[j] = fit(full[i], y[i], v[j], False)
        a, b = (y - p) ** 2, (y - q) ** 2
        m = np.vstack(pairs)
        o["chr9" if negative else "fusion"] = dict(
            n=len(y),
            pairs=len(m),
            mse=a.mean(),
            linked=b.mean(),
            reduction_pct=100 * (1 - b.mean() / a.mean()),
            swap_p=exchange(y, q, s, m, rng),
            **uncertainty(a - b, rng),
        )
    return o


def exact(extra):
    ix = np.array(list(permutations(range(len(extra)))))

    def check(y, z):
        a, b = [rankdata([r[h] for r in extra]) - 4.5 for h in (y, z)]
        if min(a @ a, b @ b) == 0:
            return None
        return [
            a @ b / np.sqrt((a @ a) * (b @ b)),
            (abs(b[ix] @ a) >= abs(b @ a)).mean(),
        ]

    return {
        k: {t: check(("Tissue", k), (t, k)) for t in ["Blood", "Serum"]}
        for k in ("TF", "9_endogenous")
    }


def projects(samples):
    case = ["PCAWG", "CPTAC", "TARGET"]
    other = ["GTEx", "TOPMed", "KPGP"]
    d = [
        r
        for r in samples
        if r[12] in case + other and (r[12] != "PCAWG" or r[9] == "Normal (blood)")
    ]
    g = np.array([r[12] for r in d])
    y = np.isin(g, case).astype(int)
    tech = np.array([[np.log(r[1]), r[3]] for r in d])
    z = np.array([rates(r) for r in d])
    models = {"technical": tech, "rates": z, "both": np.column_stack([tech, z])}
    w = np.array([1 / (g == k).sum() for k in g])
    scores = {}
    for u, v in product(case, other):
        j = np.isin(g, (u, v))
        i = ~j

        def metrics(x, i=i, j=j):
            p = expit(fit(x[i], y[i], x[j], weights=w[i] * i.sum() / 4))
            return [auc(y[j], p), np.average((p - y[j]) ** 2, weights=w[j])]

        scores[u + "/" + v] = {k: metrics(x) for k, x in models.items()}
    return {
        "counts": {k: int(sum(g == k)) for k in case + other},
        "rank": source_rank(g, y),
        "scores": scores,
    }


LOCKS = {
    "TRANSPORT.md": "93325d408f9979b1079dbe10ec769f910661674e8d9cb81c1b32347b4ef12eee",
    "ORIGIN.md": "db8600e236518afcc6924161da5419d378c451b5ad02ab73a1341216b8f595f0",
    "PEERS.md": "b199c7decd3c19e56fe795c58791fed900dedf72ab7520b4ed265e2313145c9f",
}


def study(cache, download):
    from studies.telomere.fusions.peers import compare
    from studies.telomere.fusions.source import extend
    from studies.telomere.fusions.transport import origins, stress

    for file, expected in LOCKS.items():
        if sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(file)
    lookup = extend(cache, download)

    if sha256((ROOT / "PLAN.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("planning digest")
    samples, pairs, labels, extra = read(cache, download)
    rng = np.random.default_rng(4401)
    result = {
        "plan": LOCK,
        "checks": LOCKS,
        "ridge": stress(pairs, lookup, False),
        "trees": stress(pairs, lookup, True),
        "origins": origins(pairs["blood"], lookup),
        "peers": compare(pairs["blood"], lookup),
        "assay": assay(labels, rng),
        "matched": {k: paired(v, rng) for k, v in pairs.items()},
        "extra": exact(extra),
        "source": projects(samples),
    }
    return json.loads(
        json.dumps(result, allow_nan=False), parse_float=lambda x: round(float(x), 6)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--print", action="store_true")
    a = p.parse_args()
    result = study(a.cache, a.download)
    if a.print:
        print(json.dumps(result, indent=2))
    elif result != json.loads((ROOT / "results.json").read_text()):
        raise SystemExit("replay mismatch")
    else:
        print("Matched all archived scores and sensitivity checks.")


if __name__ == "__main__":
    main()
