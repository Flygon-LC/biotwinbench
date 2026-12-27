"""Recompute and verify the cross-assay study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_triangulation import (
    INPUTS,
    order_bound,
    ridge_fit,
    standard,
    us_weights,
)
from studies.telomere.triangulation.source import load

ROOT = Path(__file__).resolve().parent
if not (ROOT / "PLAN.md").exists():
    ROOT = ROOT / "studies/telomere/triangulation"
LOCK = "83d0f6c7f916d8cb1446f14b45ac0001dea0406067b3cee1d33bb7d0539e5495"


def swap(z, w, extra, rng):
    """Disjoint near neighbors. Selection excludes the withheld and exchanged columns."""
    keep = z[:, [0, 3 - extra]]
    ds = ((keep[:, None, :] - keep[None, :, :]) ** 2).sum(-1)
    available = set(range(len(ds)))
    pairs = []
    for k in np.argsort(ds, axis=None, kind="stable"):
        i, j = divmod(int(k), len(ds))
        if i != j and i in available and j in available:
            pairs.append([i, j])
            available.difference_update((i, j))
    a, b = np.array(pairs).T
    err = z[:, :3] @ w - z[:, 3]
    delta = w[extra] * (z[b, extra] - z[a, extra])
    orig = err[a] ** 2 + err[b] ** 2
    gaps = (err[a] + delta) ** 2 + (err[b] - delta) ** 2 - orig
    draws = rng.integers(0, 2, (19999, len(a))) @ gaps
    return {
        "n_pairs": len(a),
        "distance_median": np.median(np.sqrt(ds[a, b])),
        "distance_max": np.sqrt(ds[a, b]).max(),
        "same": orig.mean() / 2,
        "exchanged": (orig + gaps).mean() / 2,
        "p": (1 + sum(draws <= 1e-12)) / 20000,
    }


def losses(z, w):
    return np.mean((z[..., :3] @ w.swapaxes(-2, -1) - z[..., 3:]) ** 2, axis=-2)


def run(x, labels, train, rng):
    z = standard(x)
    fits = [ridge_fit(train, cols) for cols in INPUTS.values()]
    w = us_weights()
    ws = np.vstack([w, *[r[0] for r in fits]])
    out = losses(z, ws)
    names = list(INPUTS) + ["other_" + i for i in INPUTS]
    draws = []
    for _ in range(100):
        rows = rng.integers(0, len(x), size=(100, len(x)))
        draws.append(losses(standard(x[rows]), ws))
    boot = np.vstack(draws)
    compare = {}
    for i, j in [
        (1, 4),
        (2, 4),
        (6, 4),
        (9, 4),
        (1, 2),
        (1, 3),
        (6, 9),
        (7, 9),
        (0, 4),
        (3, 4),
        (8, 4),
        (7, 4),
    ]:
        gain = 100 * (1 - out[j] / out[i])
        ci = np.quantile(100 * (1 - boot[:, j] / boot[:, i]), [0.025, 0.975])
        compare[names[j] + "_vs_" + names[i]] = [gain, *ci]
    rounded = losses(z, us_weights(True))

    def ranges(i):
        g = 100 * (1 - rounded[:, 4] / rounded[:, i])
        return [min(g), max(g)]

    drops = {}
    for group in np.unique(labels):
        keep = labels != group if group != "Healthy" else x[:, 0] > 0
        e = losses(standard(x[keep]), ws)
        drops["cord" if group == "Healthy" else str(group)] = {
            "n": int(keep.sum()),
            "gain": 100 * (1 - e[4] / e[[1, 2, 6, 9]]),
        }

    def native(y):
        return ((y - x[:, 3]) ** 2).mean()

    bounds = {
        k: order_bound(a, x[:, 3])
        for k, a in [
            ("q", x[:, 1:2]),
            ("aq", x[:, [0, 1]] * [-1, 1]),
            ("af", x[:, [0, 2]] * [-1, 1]),
        ]
    }
    raw = {
        k: native(x[:, :3] @ r[1][:3] + r[1][3])
        for k, r in zip(INPUTS, fits, strict=True)
    }
    raw["unaltered"] = native(x[:, 2])
    return {
        "n": len(x),
        "r": np.corrcoef(x.T),
        "opposite_penalties": [r[2] for r in fits],
        "mse": dict(zip(names, out, strict=True)),
        "gain": compare,
        "rounding": {"flow": ranges(1), "qpcr": ranges(2)},
        "omit": drops,
        "swap": {"flow": swap(z, w[-1], 2, rng), "qpcr": swap(z, w[-1], 1, rng)},
        "oracle": bounds,
        "native": raw,
    }


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v) for v in x]
    return round(float(x), 7) if isinstance(x, float) else x


def study(cache, download=False):
    if hashlib.sha256((ROOT / "PLAN.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("plan changed")
    g = load(cache, download)
    rng = np.random.default_rng(4202026)
    return rounded(
        {
            "plan": LOCK,
            "weights": us_weights(),
            "controls": run(*g["controls"], g["series"][0], rng),
            "series": run(*g["series"], g["controls"][0], rng),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--print", action="store_true")
    a = p.parse_args()
    result = json.dumps(study(a.cache, a.download), indent=2, allow_nan=False) + "\n"
    if a.print:
        print(result, end="")
    elif (ROOT / "results.json").read_text() != result:
        raise SystemExit("replay mismatch")
    else:
        print(
            "Reproduced both transfer panels, matched swaps and six calibration bounds."
        )
    if not a.print:
        from studies.telomere.triangulation.checks import checks

        if (
            hashlib.sha256((ROOT / "CHECKS.md").read_bytes()).hexdigest()
            != "5704f45e954191a4466a733bd46c6f90993b9c2427d6a26e79be4df10b5cf3ac"
            or hashlib.sha256((ROOT / "PRECISION.md").read_bytes()).hexdigest()
            != "300735d40bbbd96b9549dc9268d29ea89be1c66ac19fda984d7116b1e2ab8103"
        ):
            raise ValueError("follow-up plan changed")
        new = rounded(checks(load(a.cache)))
        if new != json.loads((ROOT / "checks.json").read_text()):
            raise SystemExit("follow-up mismatch")
        print("Verified the refits, reverse transfer, pairing and rounding checks.")
        from studies.telomere.triangulation.labs import labs

        if rounded(labs(a.cache, a.download)) != json.loads(
            (ROOT / "labs.json").read_text()
        ):
            raise SystemExit("lab mismatch")
        print("Verified both international laboratory comparisons.")
