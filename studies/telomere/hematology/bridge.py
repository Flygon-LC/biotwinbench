"""Compare a small independent reference panel with refitted linear calibration."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_hematology import align_panel

from .evaluate import HERE, bootstrap, ci, gain, main, tidy
from .link import design, gram
from .pairing import FOCAL, PAIRS, aggregate, rules
from .sources import load


def performance(m, c):
    losses = np.einsum("...ijk,...il,...ljk->...jk", c, m, c, optimize=True)
    return {k: v.mean(-1) / m[..., 0, 0] for k, v in aggregate(losses).items()}


def shift(c, w):
    adjusted = w.copy()
    adjusted[..., 0, :, :] -= (
        np.einsum("...i,...ijk->...jk", c[..., 0, :], w) / c[..., 0, 0, None, None]
    )
    return adjusted


def fit(s, c, t):
    base = rules(s, 0.05)
    out = performance(t, align_panel(s, c, base))
    out["uncalibrated"] = performance(t, base)["full"]
    for k in ["none", "all"]:
        out[k] = performance(t, align_panel(s, c, base, k))["full"]
    for k, m in [
        ("ols", s),
        (
            "pooled",
            s + c - c[..., 0, :, None] * c[..., 0, None, :] / c[..., 0, 0, None, None],
        ),
    ]:
        err = performance(t, shift(c, rules(m, 0)))
        out[k], out[k + "Base"] = err["full"], err[FOCAL]
    return out


def split(y, seed):
    i = np.random.default_rng(seed).permutation(len(y))
    return y[i[:24]], y[i[24:]]


def effects(scores):
    out = {k: gain(scores["full"], v) for k, v in scores.items() if k != "full"}
    out["margin"] = out[FOCAL] - np.max([out[k] for k in PAIRS if k != FOCAL], axis=0)
    return out


def compare(x, y):
    c, t = split(y, 149)
    scores = fit(x.T @ x, c.T @ c, t.T @ t)
    rng = np.random.default_rng(149)
    b = effects(fit(*(gram(z, bootstrap(rng, z, 2000)) for z in (x, c, t))))
    trials = [split(y, seed) for seed in range(150, 250)]
    s = np.broadcast_to(x.T @ x, (len(trials), 9, 9))
    repeat = effects(
        fit(s, *[np.stack([u.T @ u for u in col]) for col in zip(*trials, strict=True)])
    )
    return {
        "n": len(t),
        "calibration": len(c),
        "training": len(x),
        "rmse": {k: np.sqrt(v) for k, v in scores.items()},
        "comparisons": {
            k: {
                "gain": v,
                "refit": ci(b[k]),
                "positive": (repeat[k] > 0).sum(),
                "median": np.median(repeat[k]),
            }
            for k, v in effects(scores).items()
        },
    }


def run(folder, download):
    x, y = [design(d, 4) for d in load(folder, download).values()]
    return tidy(
        {
            "plan": sha256((HERE / "BRIDGE.md").read_bytes()).hexdigest(),
            "fresh": compare(y, x),
            "frozen": compare(x, y),
        }
    )


if __name__ == "__main__":
    main(run, "bridge.json")
