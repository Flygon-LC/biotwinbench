"""Fit only in China. Refit each model on exactly the same resampled people."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_adjacent import (
    GENES,
    POL,
    SHELTER,
    Risk,
    designs,
    normalize,
    panel,
    predict,
    ranks,
    summaries,
    survival,
)

from .sources import CH, SG, TC, clinical, read, verify

HERE = Path(__file__).parent
N = 1000
B = 500


def replacement(cohorts):
    genes = sorted(set.intersection(*(set(c) for c in cohorts)))
    # Match expression and spread in China only. Use a disjoint panel per draw.
    x = np.column_stack([cohorts[0][k][:, 1] for k in genes])
    m = np.c_[x.mean(0), x.std(0)]
    scaled = normalize(m, m)[0]
    pools = []
    for k in SHELTER:
        order = np.argsort(
            ((scaled - scaled[genes.index(k)]) ** 2).sum(1), kind="stable"
        )
        pools.append([genes[i] for i in order if genes[i] not in GENES][:100])
    rng = np.random.default_rng(719)

    def draw():
        while True:
            g = tuple(p[rng.integers(len(p))] for p in pools)
            if len(set(g)) == 6:
                return g

    keys = [draw() for i in range(B)]
    selected = sorted(set().union(*keys))
    draws = np.asarray([[selected.index(k) for k in g] for g in keys])
    return (
        len(genes),
        draws,
        [ranks(np.column_stack([a[k][:, 1] for k in selected])) for a in cohorts],
    )


def errors(a, b, p=0.1):
    return {k: ((v - b[0]) ** 2).mean(0) for k, v in predict(a, b, penalty=p).items()}


def gains(loss):
    return {
        k: 100 * (1 - loss["paired"].mean() / v.mean())
        for k, v in loss.items()
        if k != "paired"
    }


def intervals(reps):
    return {k: np.percentile([v[k] for v in reps], [2.5, 97.5]) for k in reps[0]}


def nulls(g, null):
    return {
        "mean": np.mean(null),
        "bounds": np.percentile(null, [2.5, 97.5]),
        "tail": (1 + np.count_nonzero(np.asarray(null) >= g - 1e-12)) / (len(null) + 1),
    }


def analyze(x, y, poly, draws, src, dst):
    a, b = panel(summaries(x), poly), panel(summaries(y), poly)
    loss = errors(a, b)
    main = gains(loss)
    rng = np.random.default_rng(1780)
    sims = []
    for _ in range(N):
        train = panel(summaries(x[rng.integers(len(x), size=len(x))]), poly)
        test = panel(summaries(y[rng.integers(len(y), size=len(y))]), poly)
        sims.append(gains(errors(train, test)))

    def gain(u, v):
        z = predict(a, b, extra=(u, v), full=False)["paired"]
        return 100 * (1 - ((z - b[0]) ** 2).mean() / loss["context"].mean())

    shuffle = [gain(a[-1], rng.permutation(b[-1])) for _ in range(B)]
    matched = [gain(src[:, j], dst[:, j]) for j in draws]
    per = 100 * (1 - loss["paired"] / loss["context"])
    return {
        "n": len(y),
        "mse": {k: z.mean() for k, z in loss.items()},
        "gain": main,
        "range": intervals(sims),
        "by_gene": dict(zip(POL if poly else SHELTER, per, strict=True)),
        "other_penalties": {str(p): gains(errors(a, b, p)) for p in (0.01, 1.0)},
        "shuffle": nulls(main["context"], shuffle),
        "matched": nulls(main["context"], matched),
    }


def surv_input(data, idx=None):
    v, x, t, s = data
    if idx is None:
        idx = slice(None)
    return designs(x[idx], summaries(v[idx])[1]), Risk(t[idx], s[idx])


def comparison(train, test, p=0.1):
    pred = survival(train, test, p)
    loss = {k: test[1].terms(z)[0] for k, z in pred.items()}
    return (
        loss,
        pred,
        {k: loss[k] - loss["paired"] for k in ["clinical", "tumor", "context"]}
        | {"product_over_paired": loss["paired"] - loss["product"]},
    )


def prognosis(x, y):
    a, b = surv_input(x), surv_input(y)
    loss, pred, main = comparison(a, b)
    rng = np.random.default_rng(286)
    sims = []
    for i in range(N):
        u, v = [surv_input(z, rng.integers(len(z[0]), size=len(z[0]))) for z in (x, y)]
        if len(u[1].event) and len(v[1].event):
            sims.append(comparison(u, v)[2])
    # Only permute the last column of the paired test design, keeping its fit.
    X, Y = normalize(a[0]["paired"], b[0]["paired"])
    beta = a[1].fit(X, 0.1)
    shuffle = []
    for _ in range(B):
        z = Y.copy()
        z[:, -1] = rng.permutation(z[:, -1])
        shuffle.append(loss["context"] - b[1].terms(z @ beta)[0])
    return {
        "people": [len(z[0]) for z in (x, y)],
        "events": [len(k[1].event) for k in (a, b)],
        "loss": loss,
        "order": {k: b[1].order(z) for k, z in pred.items()},
        "gain": main,
        "range": intervals(sims),
        "usable": len(sims),
        "shuffle": nulls(main["context"], shuffle),
        "other_penalties": {str(p): comparison(a, b, p)[2] for p in (0.01, 1.0)},
    }


def load(folder):
    cohorts, records = zip(*(read(folder, f) for f in (CH, SG, TC)), strict=True)
    data = [np.stack([c[k] for k in GENES], axis=2) for c in cohorts]
    return cohorts, data, records


def subjects(data, records, recurrence):
    out = []
    for j in range(2):
        i, x, t, s = clinical(records[j], recurrence, j == 1)
        out.append((data[j][i], x, t, s))
    return out


def run(folder):
    cohorts, data, records = load(folder)
    count, draws, repl = replacement(cohorts)
    result = {
        "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "training_pairs": len(data[0]),
        "common_symbols": count,
        "bootstrap": N,
        "null_draws": B,
    }
    for j, k in enumerate(["Singapore", "TCGA"], 1):
        result[k] = {}
        for poly, label in enumerate(["shelterin", "polymerase"]):
            result[k][label] = analyze(data[0], data[j], poly, draws, repl[0], repl[j])
            print(k, label, result[k][label]["gain"], flush=True)
    for rec, k in enumerate(["survival", "recurrence"]):
        result[k] = prognosis(*subjects(data, records, rec))
        print(k, result[k]["gain"], flush=True)
    return result


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(a) for k, a in v.items()}
    if isinstance(v, (list, np.ndarray)):
        return [rounded(a) for a in v]
    return round(float(v), 7) if isinstance(v, (float, np.floating)) else v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.download)
    s = (
        json.dumps(rounded(run(args.folder)), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    f = HERE / "results.json"
    if args.check:
        if f.read_text() != s:
            raise ValueError("Result mismatch")
        print("Aggregate replay passed")
    else:
        f.write_text(s)
