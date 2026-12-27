"""A two-period forecast compared to its duration-matched counterexample."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_infancy import Infant, slope
from studies.telomere.colonylink.evaluate import compare
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, shuffle
from .sources import load, pilot

PLAN = "c9ae0f6ee4f9f58b47842f677b68655ec8f90b6a59305d4d6df388bf76da5081"
TIME = 10.9 / (10.9 + 52)


def allocate(yhat, step, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Outside interval")
    return np.column_stack((yhat - step * (1 - fraction), yhat))


def mean_square(pred, actual):
    return np.mean((pred - actual) ** 2, axis=-1)


def forecast(t, sim):
    keep = np.isfinite(t).all(1)
    birth = np.isfinite(t[:, 0])
    second = np.isfinite(t[:, 1])
    both = birth & second
    y = sim.predict(t[birth, 0])[keep[birth]]
    v = sim.predict(t[birth, 0], until_term=True)[keep[birth]]
    updated = sim.predict(t[both, :2], after_term=True)[keep[both]]
    latest = sim.predict(t[second, 1], after_term=True)[keep[second]]
    return np.column_stack((v, y)), updated, latest


def audit(t, sim):
    path, update, latest = forecast(t, sim)
    x, v, y = t[np.isfinite(t).all(1)].T
    actual = np.column_stack((v, y))
    total = sim.early + sim.later
    origin = np.nanmean(t[:, 0])
    errors = path - actual
    first, final = errors.mean(0)
    late = final - first
    fractions = {
        "original": sim.early / total,
        "reverse": sim.later / total,
        "constant": TIME,
        "half": 0.5,
        "delayed": 0.0,
        "early": 1.0,
    }
    grid = {}
    candidates = {}
    for name, f in list(fractions.items()) + [
        (str(i), i / 100) for i in range(0, 101, 5)
    ]:
        p = allocate(path[:, 1], total, f)
        if not np.array_equal(p[:, 1], path[:, 1]):
            raise ValueError("Endpoint changed")
        if name == "original":
            np.testing.assert_allclose(p, path, atol=1e-12)
        if name in fractions:
            candidates[name] = p
        else:
            grid[name] = mean_square(p, actual).mean()
    candidates["group"] = np.tile([origin + sim.early, origin + total], (len(y), 1))
    scores = {}
    for name, p in candidates.items():
        scores[name] = {
            "mse": mean_square(p, actual).mean(),
            "term_rmse_kb": np.sqrt(np.mean((np.exp(p[:, 0]) - np.exp(v)) ** 2)),
            "gain": compare(mean_square(p, actual), mean_square(path, actual)),
        }
    year = {
        "initial": path[:, 1],
        "group": candidates["group"][:, 1],
        "repeat": x,
        "second": latest,
        "update": update,
    }

    def compare_year(name, p):
        e = p - y
        return {
            "mse": np.mean(e**2),
            "bias": e.mean(),
            "variance": e.var(),
            "rmse_kb": np.sqrt(np.mean((np.exp(p) - np.exp(y)) ** 2)),
            "gain_initial": compare(e**2, errors[:, 1] ** 2),
            "gain_update": compare(e**2, (update - y) ** 2),
        }

    indices = {
        key: (100 * np.exp(values.mean(0) - x.mean())).tolist()
        for key, values in [("observed", actual), ("forecast", path)]
    }
    return {
        "n": len(y),
        "indices": indices,
        "first_error": first,
        "later_error": late,
        "total_error": final,
        "cancellation": 1 - abs(final) / (abs(first) + abs(late)),
        "fractions": fractions,
        "paths": scores,
        "grid": grid,
        "year": {k: compare_year(k, p) for k, p in year.items()},
        "shuffle_first": shuffle(y, update, sim.memory * 0.5 * x),
        "shuffle_second": shuffle(y, update, sim.memory * 0.5 * v),
    }


def uncertainty(t, blood, dev, blocks, later, reps=10000):
    rng = np.random.default_rng(391554)
    pairs = blood[rng.integers(len(blood), size=(reps, len(blood)))].mean(1)
    early = np.log(pairs[:, 1:] / pairs[:, :1])
    x, y = dev.T
    raw = np.column_stack((np.ones(len(x)), x, y, x * x, x * y))
    moments = np.stack([raw[blocks == b].sum(0) for b in np.unique(blocks)])
    n, sx, sy, xx, xy = (
        moments[rng.integers(len(moments), size=(reps, len(moments)))].sum(1).T
    )
    memory = ((xy - sx * sy / n) / (xx - sx * sx / n))[:, None]
    a, b, c = t[rng.integers(len(t), size=(reps, len(t)))].transpose(2, 0, 1)
    valid = np.isfinite(a + b + c)
    keep = valid.sum(1) >= 3
    mu = np.nanmean(a, axis=1, keepdims=True)
    mu2 = np.nanmean(0.5 * (a + b), axis=1, keepdims=True) + 0.5 * early
    term = mu + memory * (a - mu) + early
    approx = mu + memory * (a - mu) + (early + later) * TIME
    end = term + later
    updated = mu2 + memory * (0.5 * (a + b + early) - mu2) + later
    group = mu + early + later

    def gain(base, new):
        v = np.where(valid, base, 0).sum(1)[keep]
        w = np.where(valid, new, 0).sum(1)[keep]
        if (v <= 0).any():
            raise ValueError("Undefined change")
        return np.quantile(100 * (1 - w / v), [0.025, 0.5, 0.975]).tolist()

    e = (end - c) ** 2
    return {
        "kept": int(keep.sum()),
        "original_vs_constant": gain(e + (approx - b) ** 2, e + (term - b) ** 2),
        "year_vs_group": gain((group - c) ** 2, e),
        "year_vs_repeat": gain((a - c) ** 2, e),
        "update_vs_initial": gain(e, (updated - c) ** 2),
    }


def analyze(folder):
    data, steps, dev, blocks = load(folder)
    t = data["preterm"][1]
    blood = pilot(folder)
    early = float(np.log(blood[:, 1].mean() / blood[:, 0].mean()))
    sim = Infant(*steps[:2], slope(dev))
    return {
        "plan": PLAN,
        "main": audit(t, sim),
        "rounded_early": early,
        "rounded": audit(t, Infant(early, sim.later, sim.memory)),
        "uncertainty": uncertainty(t, blood, dev, blocks, sim.later),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "PATH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    text = json.dumps(clean(analyze(args.folder)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "path.json").read_text() != text:
            raise SystemExit("Trajectory check mismatch")
        print("First-year path check matched.")
    else:
        print(text, end="")
