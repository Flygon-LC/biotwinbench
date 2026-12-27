"""Reproduce the unranked panel transfer test from public processed data."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_panels import (
    DIRECT,
    EXTRA,
    GROWTH,
    PANEL,
    designs,
    expressed,
    fit,
    labels,
    link,
    metrics,
    predict,
    unknown_bounds,
)
from studies.telomere.panels.sources import digest, load

ROOT = Path(__file__).parent
PLANS = {
    "PLAN.md": "e2f2908a16f394a75a1df00ee6771d8882702e7bb968f915cd5cd820e6e7e7d8",
    "MAPPING.md": "a229fe283af2527b155031400d25d0afa4454f7b183ec676200bfc6c5f9abcd6",
}
COMP = [("linked", k) for k in ["clinical", "growth", "ends", "stress", "add"]] + [
    ("expanded_link", "expanded"),
    ("growth", "clinical"),
    ("add", "growth"),
]


def score(p, y):
    return np.mean((p - y) ** 2)


def gain(a, b):
    return 100 * (1 - a / b)


def q(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def take(d, ix):
    return {k: v[ix] for k, v in d.items()}


def assess(A, y, B, t, penalty=0.03):
    w = {k: fit(x, y, penalty) for k, x in A.items()}
    pred = {k: predict(w[k], v) for k, v in B.items()}
    return w, pred, {k: metrics(t, p) for k, p in pred.items()}


def refit(A, y, B, t, comp, loops):
    rng = np.random.default_rng(4620)
    errors = {k: np.empty(loops) for k in A}
    for r in range(loops):
        i = rng.integers(0, len(y), len(y))
        j = rng.integers(0, len(t), len(t))
        for k, v in A.items():
            errors[k][r] = score(predict(fit(v[i], y[i]), B[k])[j], t[j])
    return {a + "_vs_" + b: q(gain(errors[a], errors[b])) for a, b in comp}


def shuffled(groups, rng):
    idx = np.arange(len(groups))
    for g in np.unique(groups):
        i = np.where(groups == g)[0]
        idx[i] = rng.permutation(i)
    return idx


def strata(x, age):
    return x[:, 1] * 10 + x[:, 2] * 2 + (x[:, 0] >= 548) * int(age)


def assignment(B, t, z, w, m):
    rng = np.random.default_rng(4621)
    base = B["growth"]
    block = B["linked"][:, -9:-2]
    true = m["linked"]["brier"]
    groups = strata(z, True)
    stats = []
    for _ in range(999):
        r = block.copy()
        r[:, :4] = block[shuffled(groups, rng), :4]
        p = score(predict(w["linked"], np.column_stack([base, link(r)])), t)
        a = score(predict(w["add"], np.column_stack([base, r])), t)
        stats.append([p, a - p])
    l, d = np.array(stats).T
    return {
        "overall_p": (1 + np.sum(l <= true + 1e-12)) / 1000,
        "increment_p": (1 + np.sum(d >= m["add"]["brier"] - true - 1e-12)) / 1000,
        "shuffled_error": q(l),
    }


def matched_panels(a, keys, i):
    rng = np.random.default_rng(4622)
    active = sorted(keys - set(GROWTH + EXTRA + PANEL + DIRECT))

    def corr(x):
        z = x - x.mean(0)
        norm = np.linalg.norm(z, axis=0)
        return (z / np.maximum(norm, 1e-12)).T @ u

    avg = expressed(a, GROWTH)[i].mean(1)
    u = (avg - avg.mean()) / np.linalg.norm(avg - avg.mean())
    c = corr(expressed(a, active)[i])
    targets = corr(expressed(a, PANEL)[i])
    matches = [np.argsort(abs(c - v), kind="stable")[:100] for v in targets]
    for _ in range(499):
        pick = []
        for idx in matches:
            choice = rng.choice(idx)
            while choice in pick:
                choice = rng.choice(idx)
            pick.append(choice)
        genes = [active[k] for k in pick]
        yield genes


def alternatives(A, y, B, t, a, b, keys, i, j, m):
    wins = []
    for genes in matched_panels(a, keys, i):
        W = np.column_stack([A["growth"], link(expressed(a, genes)[i])])
        T = np.column_stack([B["growth"], link(expressed(b, genes)[j])])
        wins.append(gain(score(predict(fit(W, y), T), t), m["growth"]["brier"]))
    g = gain(m["linked"]["brier"], m["growth"]["brier"])
    return {
        "observed": g,
        "median": np.median(wins),
        "p95": np.quantile(wins, 0.95),
        "at_least_as_good": int(np.sum(np.array(wins) >= g)),
        "available": len(keys - set(GROWTH + EXTRA + PANEL + DIRECT)),
    }


def direction(x, a, z, b, keys, loops):
    src = designs(x, a)
    dst = designs(z, b)
    _, i, y = labels(x)
    valid, j, t = labels(z)
    A, B = take(src, i), take(dst, j)
    w, p, m = assess(A, y[i], B, t[j])
    out = {
        "scores": m,
        "gain_pct": {
            k + "_vs_" + v: gain(m[k]["brier"], m[v]["brier"]) for k, v in COMP
        },
    }
    out["unknown"] = {
        "missing_clinical": int((~valid).sum()),
        "unresolved": int((valid & ~j).sum()),
    }
    for k in ["growth", "add"]:
        out["unknown"][k] = unknown_bounds(
            t[valid],
            predict(w["linked"], dst["linked"][valid]),
            predict(w[k], dst[k][valid]),
            j[valid],
        )
    out["sensitivity"] = {
        str(lam): assess(A, y[i], B, t[j], lam)[2] for lam in [0.003, 0.3]
    }
    _, u, yt = labels(x, 1825)
    _, v, tt = labels(z, 1825)
    out["sensitivity"]["five_year"] = assess(take(src, u), yt[u], take(dst, v), tt[v])[
        2
    ]
    for k, mask in {"stage4": z[j, 1] == 4, "no_amp": z[j, 2] == 0}.items():
        out["sensitivity"][k] = {
            name: metrics(t[j][mask], pred[mask]) for name, pred in p.items()
        }
    out["shuffle"] = assignment(B, t[j], z[j], w, m)
    out["random"] = alternatives(A, y[i], B, t[j], a, b, keys, i, j, m)
    out["bootstrap"] = refit(A, y[i], B, t[j], COMP, loops)
    return out


def same_people(x, r, a, loops):
    valid, known, y = labels(x)
    rng = np.random.default_rng(4623)
    g = strata(x[valid], False)

    def ext(v):
        base = designs(x, v)["growth"]
        direct = expressed(v, DIRECT)
        return {
            "growth": base,
            "three": np.column_stack([base, direct]),
            "product": np.column_stack(
                [base, direct, direct[:, 0] * direct[:, 1:].mean(1)]
            ),
        }

    ra = ext(r)
    ag = ext(a)

    def norm(v):
        u = rankdata(v[valid])
        return (u - u.mean()) / np.linalg.norm(u - u.mean())

    out = {}
    for k in DIRECT + PANEL:
        s, h = norm(r[k]), norm(a[k])
        vals = np.array([s @ h[shuffled(g, rng)] for _ in range(999)])
        out[k] = {
            "rho": s @ h,
            "p": (1 + np.sum(vals >= s @ h - 1e-12)) / 1000,
            "shuffled": q(vals),
        }
    train = known & (x[:, 5] == 1)
    test = known & (x[:, 5] == 2)
    comp = [("three", "growth"), ("product", "growth"), ("product", "three")]
    for k, c, d in [("rna", ra, ra), ("array", ag, ag), ("swap", ra, ag)]:
        A, B = take(c, train), take(d, test)
        _, _, m = assess(A, y[train], B, y[test])
        out[k] = {
            "training_n": int(train.sum()),
            "scores": m,
            "gain_pct": {
                f + "_vs_" + v: gain(m[f]["brier"], m[v]["brier"]) for f, v in comp
            },
            "bootstrap": refit(A, y[train], B, y[test], comp, loops),
        }
    return out


def gate(out):
    for k in ["rna_to_nrc", "nrc_to_rna", "array_to_nrc", "nrc_to_array"]:
        r = out[k]
        for u, v in COMP[:6]:
            if r["gain_pct"][u + "_vs_" + v] <= 0:
                return False
            if "rna" in k and r["bootstrap"][u + "_vs_" + v][0] <= 0:
                return False
        if "rna" in k and (
            max(r["shuffle"]["overall_p"], r["shuffle"]["increment_p"]) >= 0.05
            or r["random"]["observed"] <= r["random"]["p95"]
        ):
            return False
    return True


def run(root, download, loops):
    if any(digest(ROOT / k) != h for k, h in PLANS.items()):
        raise ValueError("design file changed")
    x, z, r, a, b = load(root, download)
    keys = r.keys() & a.keys() & b.keys()
    if any(k in b for k in DIRECT):
        raise ValueError("NRC coverage changed")
    out = {
        "plans": PLANS,
        "refits": loops,
        "shared_genes": len(keys),
        "same": same_people(x, r, a, loops),
    }
    for name, src, sa, dst, sb in [
        ("rna_to_nrc", x, r, z, b),
        ("nrc_to_rna", z, b, x, r),
        ("array_to_nrc", x, a, z, b),
        ("nrc_to_array", z, b, x, a),
    ]:
        out[name] = direction(src, sa, dst, sb, keys, loops)
    out["pass"] = gate(out)
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: float(f"{float(x):.8g}")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--print", action="store_true")
    args = p.parse_args()
    result = run(args.folder, args.download, 2000)
    if args.print:
        print(json.dumps(result, indent=2))
    elif result != json.loads((ROOT / "results.json").read_text()):
        raise SystemExit("Replay mismatch")
    else:
        print(
            "All forecasts, assay checks, alternative panels and uncertainty estimates match."
        )
