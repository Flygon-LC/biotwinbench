"""Same-input controls trained on early measurements only."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_attrition import refits

from .evaluate import compare

PLAN = "3ed9e16aa9c09acec773f80717f6ef23f790925deeacea184e06bcf59c49ee03"


def run(inputs):
    if sha256(Path(__file__).with_name("REFIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    seq, opt, _, _, _ = inputs
    out = {"plan": PLAN}
    for k, x, j, dt, history in [
        ("sequence", seq, 3, [11, 21.1], None),
        ("optical", opt, 1, [16], opt[:2]),
    ]:
        preds = refits(seq[:4], history)
        mask = x[:, :, 0].min(0) > 0
        arms = np.flatnonzero(mask)
        loss = x[j, :, 1] - x[j + 1 :, :, 1]
        err = {
            key: ((loss - np.outer(dt, z))[:, mask]) ** 2 for key, z in preds.items()
        }

        def vs(other, err=err, arms=arms):
            return compare(err["latest"], err[other], arms)

        # Same shared denominator on every replicate.
        delta = compare(
            err["latest"] - err["first"] + err["shared"], err["shared"], arms
        )
        out[k] = {
            "rmse": {name: float(np.sqrt(v.mean())) for name, v in err.items()},
            "against_shared": {
                name: compare(v, err["shared"], arms)
                for name, v in err.items()
                if name != "shared"
            },
            "versus": {name: vs(name) for name in err if name != "latest"},
            "gain_difference": delta,
        }
    return out
