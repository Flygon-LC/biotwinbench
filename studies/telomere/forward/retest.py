"""Follow-up tests of specificity, estimator choice and within-family resolution."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_forward import (
    bootstrap_ridge,
    folds,
    forecasts,
    paired_ridge,
    state_design,
)

from .evaluate import ci, gain, samples
from .sources import Panel, load


def repeat(p, iterations=20, small=False):
    pred = {}
    for j in range(iterations):
        f = folds(p.family, 5, 7341 + j)

        def add(key, v, store=pred):
            store.setdefault(key, []).append(v)

        for kind in ["own", "paired"] if small else ["own", "paired", "empty", "mean"]:
            for quad, clip in (
                [(False, False)]
                if small or kind in ("empty", "mean")
                else [(False, False), (True, False), (False, True)]
            ):
                estimates = paired_ridge(
                    p.trend, p.markers, p.target, p.family, f, kind, quad, clip
                )
                name = kind + ("_quadratic" if quad else "_clipped" if clip else "")
                add(name, estimates[:, 0])
                if name == "paired" and not small:
                    add("swapped", estimates[:, 1])
        if not small:
            q, _ = forecasts(p.trend, p.markers, p.target, f, np.ones((1, len(f))))
            rev, _ = forecasts(
                p.trend, p.markers[:, ::-1], p.target, f, np.ones((1, len(f)))
            )
            add("fixed_mean", (q["masked"][0] + rev["masked"][0]) / 2)
    return {k: np.array(v) for k, v in pred.items()}


def bootstrap(p, n=1000):
    groups = p.family
    f = folds(groups)
    counts = samples(groups, np.random.default_rng(42723), n)
    w = np.vstack([np.ones(len(groups)), counts])
    scores = {}
    for k in ["own", "paired"]:
        design = state_design(p.trend, p.markers, k)
        pred = np.vstack(
            [
                bootstrap_ridge(design, p.target, groups, f, w[i : i + 100])
                for i in range(0, n + 1, 100)
            ]
        )
        scores[k] = (w * (pred - p.target) ** 2).sum(1) / w.sum(1)
    g = gain(scores["paired"], scores["own"])
    return ci(g[0], g[1:])


def subset(p, keep):
    return Panel(*(getattr(p, key)[keep] for key in Panel.__dataclass_fields__))


def analyze(p):
    sims = repeat(p)
    preds = {k: v.mean(0) for k, v in sims.items()}
    errors = {k: z - p.target for k, z in preds.items()}
    counts = samples(p.family, np.random.default_rng(1192), 2000)

    def diff(a, b):
        return ci(gain(a @ a, b @ b), gain(counts @ (a * a), counts @ (b * b)))

    gains = {k: diff(errors["paired"], e) for k, e in errors.items() if k != "paired"}
    for suffix in ("quadratic", "clipped"):
        gains[suffix + "_matched"] = diff(
            errors["paired_" + suffix], errors["own_" + suffix]
        )
    split = gain(
        ((sims["paired"] - p.target) ** 2).mean(1),
        ((sims["own"] - p.target) ** 2).mean(1),
    )
    g = p.family
    pairs = np.array(
        [np.flatnonzero(g == i) for i in np.unique(g) if (g == i).sum() == 2]
    )
    i, j = pairs.T
    y = p.target

    def partition(e):
        shared = (e[i] + e[j]) / 2
        gap = e[i] - e[j]
        return {
            "family_mse": float(np.mean(shared**2)),
            "individual_mse": float(np.mean(gap**2) / 4),
            "gap_rmse": float(np.sqrt(np.mean(gap**2))),
            "correct": int(((y[i] - y[j]) * (y[i] - y[j] + gap) > 0).sum()),
        }

    decomposed = {k: partition(e) for k, e in errors.items()}
    own = errors["own"]
    joint = errors["paired"]
    d1 = joint[i] - joint[j]
    d0 = own[i] - own[j]
    gap = y[i] - y[j]
    ix = np.random.default_rng(20034).integers(len(pairs), size=(2000, len(pairs)))

    def compare(x, z):
        return ci(gain(x @ x, z @ z), gain((x[ix] ** 2).mean(1), (z[ix] ** 2).mean(1)))

    def point(mask):
        return float(gain(np.sum(joint[mask] ** 2), np.sum(own[mask] ** 2)))

    def single(reverse):
        indices = np.unique(g[::-1] if reverse else g, return_index=True)[1]
        q = subset(p, (len(g) - 1 - indices) if reverse else indices)
        r = repeat(q, small=True)
        return float(
            gain(
                np.sum((r["paired"].mean(0) - q.target) ** 2),
                np.sum((r["own"].mean(0) - q.target) ** 2),
            )
        )

    sex = p.trend[:, 3]
    checks = {
        k: point(v)
        for k, v in {
            "women": sex == 1,
            "men": sex == 0,
            "young": p.trend[:, 1] < 0,
            "older": p.trend[:, 1] >= 0,
            "near": p.gap < 10,
            "far": p.gap >= 10,
            "close": np.abs(p.trend[:, 6]) <= 0.2,
        }.items()
    }
    checks["worst_drop"] = min(point(g != a) for a in np.unique(g))
    checks["first"] = single(False)
    checks["last"] = single(True)
    refit = bootstrap(p)
    return {
        "refit": refit,
        "fixed_gain": gains,
        "rmse": {k: float(np.sqrt((v**2).mean())) for k, v in errors.items()},
        "split_gain": split.tolist(),
        "checks": checks,
        "pairs": len(pairs),
        "partition": decomposed,
        "tie_gap_rmse": float(np.sqrt((gap**2).mean())),
        "gap_over_tie": compare(d1, gap),
        "gap_over_own": compare(d1, d0),
        "mean_over_own": compare(joint[i] + joint[j], own[i] + own[j]),
        "passed": bool(
            refit[1] > 0
            and min(checks[k] for k in ("men", "women", "first", "last")) > 0
        ),
    }


def run(folder):
    if (
        sha256(Path(__file__).with_name("RETEST.md").read_bytes()).hexdigest()
        != "8e7ea5272ecdcd80844ab07854ee6d60b3a3cc5ca56851390f380b65388a7005"
    ):
        raise ValueError("analysis changed")
    return analyze(load(folder)[0])


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
