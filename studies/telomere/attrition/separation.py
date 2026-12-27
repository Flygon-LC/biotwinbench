"""Check the impact of reusing noisy origin measurements."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_attrition import separate

from .evaluate import compare

PLAN = "79d292e8ea1ab9baaf960e0005a78f8d53843dd36f69d04358b269474dafdd61"


def artifact(coefficient, var):
    return (2 * coefficient - coefficient**2) * var


def run(inputs, opt_var):
    if (
        sha256(Path(__file__).with_name("SEPARATION.md").read_bytes()).hexdigest()
        != PLAN
    ):
        raise ValueError("Plan changed")
    seq, opt, _, _, _ = inputs
    ok = opt[:, :, 0].min(0) > 0
    out = {"plan": PLAN}
    for name, data, other, var, j, dt, mask in [
        (
            "full",
            seq,
            opt,
            seq[3, :, 3] ** 2 / seq[3, :, 0],
            3,
            [11.0, 21.1],
            np.ones(len(ok), bool),
        ),
        ("sequence", seq, opt, seq[3, :, 3] ** 2 / seq[3, :, 0], 3, [11.0, 21.1], ok),
        ("optical", opt, seq, opt_var[1], 1, [16.0], ok),
    ]:
        arms = np.flatnonzero(mask)
        pred = separate(seq[:4], data[j, :, 1], data[0, :, 1], other[0, :, 1], dt, mask)
        c = pred.pop("coefficient")
        if name == "full":
            pred.pop("other")
        obs = (data[j, :, 1] - data[j + 1 :, :, 1])[:, mask]
        err = {k: (z - obs) ** 2 for k, z in pred.items()}
        expected = artifact(c, var[mask])
        gain = err["shared"] - err["latest"]
        res = {
            k: compare(v, err["shared"], arms) for k, v in err.items() if k != "shared"
        }
        res["first_vs_fit"] = compare(err["first"], err["linear"], arms)
        res["latest_vs_fit"] = compare(err["latest"], err["linear"], arms)
        out[name] = {
            "ends": len(arms),
            "chromosomes": len(set(arms // 2)),
            "observed_kb2": float(gain.mean()),
            "nominal_kb2": float(expected.mean()),
            "noise_multiple": float(gain.mean() / expected.mean()),
            "comparisons": res,
        }
    return out
