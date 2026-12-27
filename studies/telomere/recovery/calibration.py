"""Transfer to published group summaries with unknown scan covariances."""

import argparse
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import NormalDist

from biotwinbench.simulators.telomere_recovery import forecast_rules, residual_bounds

from .evaluate import HERE, clean, load

LOCK = "05c04bd8383228fa068647201d12d6d979ab36032623caa5b420d655e56cf8ef"
# n, T/R/day-seven (or growth) means, same-order SDs, third variable.
SITES = {
    "Kim": (50, [1337.12, 524.30, 717.38], [279.0, 129.37, 139.16], "volume"),
    "Lee": (525, [1164.5, 412.1, 374.2], [239.4, 96.3, 117.3], "growth"),
}


def site(inputs, rules):
    n, means, sds, kind = inputs
    volume = kind == "volume"
    if kind not in ("volume", "growth"):
        raise ValueError("Unknown volume definition")
    t, r, z = means
    gap = t - r
    growth = z - r if volume else z

    def error(a, b):
        return residual_bounds([a, b + int(volume), -1], means, sds, n)

    # On [0,1], the upper bound on residual SD is affine in a.
    mult = NormalDist().inv_cdf(1 - 0.05 / (2 * len(SITES))) / sqrt(n)
    u = mult * error(0, 0)["sd"][1]
    v = mult * error(1, -1)["sd"][1] - u
    if not gap > abs(v) or not 0 <= growth <= gap:
        raise ValueError("Check inversion domain")
    return {
        "n": n,
        "missing": gap,
        "growth": growth,
        "fraction": growth / gap,
        "sensitivity": [
            max(0, (growth - u) / (gap + v)),
            min(1, (growth + u) / (gap - v)),
        ],
        "models": {k: error(*w) for k, w in rules.items()},
    }


def study(data):
    if sha256((HERE / "CALIBRATION.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Check transfer design")
    rules = forecast_rules(data[:, 4], data[:, 12] / 100, data[:, 3] == 1)
    sites = {k: site(v, rules) for k, v in SITES.items()}
    a, b = sites.values()
    optimum = (a["growth"] + b["growth"]) / (a["missing"] + b["missing"])
    return {
        "protocol": LOCK,
        "rules": rules,
        "sites": sites,
        "minimax_fraction": optimum,
        "bias_floor_cc": abs(optimum * a["missing"] - a["growth"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (
        json.dumps(clean(study(load(args.folder))), indent=2, allow_nan=False) + "\n"
    )
    out = HERE / "calibration.json"
    if args.check:
        if out.read_text() != result:
            raise SystemExit("Calibration replay mismatch")
        print("Calibration bounds match.")
    else:
        out.write_text(result)
