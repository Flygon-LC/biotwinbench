"""Three-month transport from rounded, published aggregate measurements."""

import argparse
import json
from math import sqrt

from biotwinbench.simulators.telomere_graft import GAP
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE


def error(n, mean, sd, gap):
    """Empirical RMSE from a sample mean and sample standard deviation."""
    return sqrt((mean - gap) ** 2 + (1 - 1 / n) * sd**2)


def report(n, mean, sd):
    predicted = error(n, mean, sd, GAP)
    carry = error(n, mean, sd, 0)
    # Enclose all combinations of rounding errors. Values on a single side of GAP.
    step = 0.005 if n == 75 else 0.0005
    lo = error(n, mean + step, sd - step, GAP)
    hi = error(n, mean - step, sd + step, GAP)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "rmse": predicted,
        "display_bounds": [lo, hi],
        "same": carry,
        "gap_refit": error(n, mean, sd, mean),
        "gain_over_same": 100 * (1 - (predicted / carry) ** 2),
    }


def regression(d, ysd, r):
    def fit(scale, correlation):
        return scale * sqrt((1 - 1 / d["n"]) * (1 - correlation**2))

    value = fit(ysd, r)
    lo, hi = fit(ysd - 0.05, r + 0.005), fit(ysd + 0.05, r - 0.005)
    return {
        "rmse": value,
        "display_bounds": [lo, hi],
        "gain": 100 * (1 - (d["rmse"] / value) ** 2),
        "gain_bounds": [
            100 * (1 - (d["display_bounds"][1] / lo) ** 2),
            100 * (1 - (d["display_bounds"][0] / hi) ** 2),
        ],
    }


def overlap(n, count, mean, sd, shift):
    """Lower bound on MSE savings over copying, after any count deletions.

    sd is an upper bound on population SD, also conservative for sample SD.
    """
    if count < 0 or count >= n or shift <= 0 or sd < 0:
        raise ValueError("Invalid removal stress")
    floor = mean - sd * sqrt(count / (n - count))
    return {
        "remaining_mean_floor": floor,
        "mse_saving_floor": 2 * shift * floor - shift**2,
    }


def study():
    # Lai Fig 1 rows 1–2, Fig 3 and Table 2. Use reported paired differences.
    out = {}
    for name, delta, s, recipient_sd, ra, rb, rt in [
        ("SB", 0.52, 0.34, 0.7, 0.50, 0.16, 0.90),
        ("TeSLA", 0.47, 0.34, 0.4, 0.42, 0.13, 0.76),
    ]:
        d = report(75, delta, s)
        d["fits"] = {
            k: regression(d, recipient_sd, r)
            for k, r in [("donor_age", ra), ("recipient_age", rb), ("donor", rt)]
        }
        out[name] = d
    # Gadalla Fig 1 results text. The 384 total includes 14 without a paired value.
    out["expanded"] = report(370, 0.444, 0.358)
    # Post-score overlap stress. Round every reported input against the claim.
    out["removal"] = {
        "original": overlap(370, 75, 0.4435, 0.3585, GAP),
        "early_calibration": overlap(370, 75, 0.4435, 0.3585, 0.52),
        "allow_rounding": overlap(370, 75, 0.4435, 0.3585, 0.525),
        "one_more": overlap(370, 76, 0.4435, 0.3585, 0.525),
        "calibrated_rmse": error(370, 0.444, 0.358, 0.52),
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    out = HERE / "early.json"
    result = json.dumps(clean(study()), indent=2) + "\n"
    if p.parse_args().check:
        if out.read_text() != result:
            raise SystemExit("Early donor analysis mismatch")
        print("Early donor analysis matches.")
    else:
        out.write_text(result)
