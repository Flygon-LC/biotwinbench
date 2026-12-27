"""Post-scoring challenge with a correlation-weighted genome-wide comparator."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_panels import arm_fit, expressed, genome_kernel
from studies.telomere.panels import arm, sequence
from studies.telomere.panels.evaluate import ROOT, gain
from studies.telomere.panels.sources import digest

PLAN = "da0382394ccb9300e7a3a4a86c755fd066b976361a4652a46da43be008d9574c"
GRID = [(size, lam, w) for size in [0, 1] for lam, w in arm.GRID]
ADD = [0.0, 0.1, 1.0, 10.0]


def features(x, y, z, ix):
    rank = np.argsort(-abs(arm.rescale(x).T @ arm.rescale(y)), axis=0, kind="stable").T
    sets = [[k[:20], k[: len(i)], i] for k, i in zip(rank, ix, strict=True)]
    return genome_kernel(x, z), [
        [genome_kernel(x[:, s], z[:, s]) for s in cols] for cols in sets
    ]


def fit3(block, y, j, config, extra):
    base, ks = block
    ix, l, w = config
    combined = tuple(a + w * b for a, b in zip(base, ks[j][ix], strict=True))
    return arm_fit(combined, ks[j][2], y[:, j], l, extra)


def tune(x, y, ix):
    folds = []
    for v in np.array_split(np.random.default_rng(4650).permutation(len(y)), 5):
        u = np.setdiff1d(np.arange(len(y)), v)
        folds.append((features(x[u], y[u], x[v], ix), y[u], y[v]))
    settings = []
    for j in range(6):

        def error(c, w, j=j):
            return sum(
                np.sum((fit3(f, a, j, c, w) - b[:, j]) ** 2) for f, a, b in folds
            )

        best = min(GRID, key=lambda c, error=error: error(c, 0))
        add = min(ADD, key=lambda w, error=error, best=best: error(best, w))
        settings.append((best, add))
    return settings


def run(x, y, z, t, ix, splits, original, swap=True):
    settings = tune(x, y, ix)
    block = features(x, y, z, ix)
    a = np.stack([fit3(block, y, j, c, 0) for j, (c, _) in enumerate(settings)], axis=1)
    b = np.stack([fit3(block, y, j, c, w) for j, (c, w) in enumerate(settings)], axis=1)
    d = np.stack(
        [
            arm_fit(block[0], block[1][j][2], y[:, j], *opt)
            for j, opt in enumerate(original["tuning"]["mix"])
        ],
        axis=1,
    )
    out = {"settings": settings}
    rng = np.random.default_rng(4661)
    for k, v in splits.items():
        np.testing.assert_allclose(
            ((t[v] - d[v]) ** 2).mean(0), original[k]["mse"]["mix"], atol=1e-7
        )
        idx = rng.choice(v, size=(2000, len(v)))
        result = {}
        ref = (t - a) ** 2
        for name, p in [("arm", d), ("added", b)]:
            loss = (t - p) ** 2
            result[name] = {
                "gain": gain(loss[v].mean(), ref[v].mean()),
                "other_four": gain(loss[v, 2:].mean(), ref[v, 2:].mean()),
                "range": np.quantile(
                    gain(loss[idx].mean((1, 2)), ref[idx].mean((1, 2))), [0.025, 0.975]
                ).tolist(),
            }
        if swap:
            result["panels"] = sequence.other_panels(x, y, z[v], t[v], ix)
        out[k] = result
    return out


def evaluate(folder):
    if digest(ROOT / "STRESS.md") != PLAN:
        raise ValueError("plan")
    x, y, z, t, ix, _, splits = arm.data(folder, False)
    out = {
        "plan": PLAN,
        "array": run(
            x, y, z, t, ix, splits, json.loads((ROOT / "arm.json").read_text())
        ),
    }
    series = json.loads((ROOT / "sequence.json").read_text())
    train, m, studies = sequence.data(folder, False)
    for i, label in enumerate(["tumor", "adjacent"]):
        batches = [q[i] for q in studies]
        (x, y), ix, _, genes = sequence.pack(
            train, m, batches + ([q[0] for q in studies] if i else [])
        )
        z, t = [expressed(batches[0], g) for g in (genes, arm.TARGETS)]
        out[label] = run(
            x, y, z, t, ix, {"fpkm": np.arange(len(t))}, series[label], False
        )
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: float(f"{float(x):.8g}")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--print", action="store_true")
    args = p.parse_args()
    r = evaluate(args.folder)
    if args.print:
        print(json.dumps(r, indent=2))
    elif r != json.loads((ROOT / "stress.json").read_text()):
        raise SystemExit("comparison mismatch")
    else:
        print("Post-scoring comparisons reproduced.")
