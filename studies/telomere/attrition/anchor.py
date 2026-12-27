"""After scoring, check the role of the anchor and common drift."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_attrition import anchors

from .evaluate import compare
from .sources import ARMS

PLAN = "67cd809f0482b96621c944f8b6527ebd27a1c1a5af3a97e74503088f814ca5c9"


def report(pred, target, mask):
    arms = np.flatnonzero(mask)
    common = (pred["shared"] - target)[:, arms]
    worst = (common**2).mean(0).argmax()
    share = (common**2).mean(0)[worst] / (common**2).sum() * len(common)
    out = {
        "ends": len(arms),
        "worst": ARMS[arms[worst]],
        "share": float(share),
        "models": {},
    }
    for key, z in pred.items():
        err = (z - target)[:, arms]
        if key == "swapped":
            ok = np.isfinite(err).all(0)
            out["pair_count"] = int(ok.sum()) // 2
            out["right_vs_swap"] = compare(
                ((pred["proportional_local"] - target)[:, arms[ok]]) ** 2,
                err[:, ok] ** 2,
                arms[ok],
            )
            continue
        if not np.isfinite(err).all():
            raise ValueError("Missing forecast")
        out["models"][key] = {
            "rmse": float(np.sqrt((err**2).mean())),
            "bias": err.mean(1).tolist(),
            "shift_explains": float((err.mean(1) ** 2).mean() / (err**2).mean()),
            "versus_shared": compare(err**2, common**2, arms),
        }
    return out


def run(inputs):
    if sha256(Path(__file__).with_name("ANCHOR.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    seq, optical, _, times, _ = inputs
    a = anchors(seq[:4], times, [11.0, 21.1])
    b = anchors(seq[:4], times, [16.0], optical[:2])
    return {
        "plan": PLAN,
        "sequence": report(a, seq[4:, :, 1], np.ones(len(ARMS), bool)),
        "optical": report(b, optical[2:, :, 1], optical[:, :, 0].min(0) > 0),
    }
