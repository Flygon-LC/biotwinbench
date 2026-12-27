"""Retrospective empirical shrinkage and overlap stress. See CONTRACTION.md."""

import argparse
import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_graft import GAP_SLOPE, adjusted, predict
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, compare
from .sources import load


def deletion_cap(x, z, c, k=GAP_SLOPE, w=3.5):
    """Per-observation upper bound on the advantage that deletion can remove."""
    if w <= 0:
        raise ValueError("Weight must be positive")
    return ((w - 1) * k * x + 2 * z - (w + 1) * c) ** 2 / (4 * w)


def lower_bound():
    """Exact rational lower bound in squared kb. Assumes unchanged overlapping values."""
    # D for all 384 is bounded. Removing any 14 cannot yield the smaller root.
    floor2 = (383 * F(".785") ** 2 - 14 * F("3.135") ** 2 * F(384, 370)) / 369
    d = F(".14164")
    k = F(".17425")
    u = F(".885") * F(".695") + d
    if (
        float(k) != round(GAP_SLOPE, 8)
        or d**2 > F(".3575") ** 2 - (1 - F(".885") ** 2) * F(".705") ** 2
        or floor2 <= (F(".895") * F(".705") - d) ** 2
        or (1 - k) * d <= k * F(".895") * F(".705")
    ):
        raise ValueError("Cannot certify root and monotonicity")
    # Full-sample quadratic in |c|. Control subtracts .52 + c.
    var = 369 * (2 * k * d * u - k**2 * u**2)
    means = 370 * (2 * k * F(".0305") * F(".0755") - k**2 * F(".042") ** 2)
    # Bound the total overlap advantage by the entire source sum of squares.
    w = F(7, 2)
    a, b = (w - 1) * k, w + 1
    sd = a * F(".85")
    offset = a * F(".05") + F(".01")
    n = 75
    cap = (
        (n - 1)
        * (sd**2 + 4 * F(".345") ** 2 + 4 * sd * F(".345") * F(".415"))
        / (4 * w)
    )
    constant = var + means - cap - n * offset**2 / (4 * w)
    half_linear = 370 * F(".0765") + n * offset * b / (4 * w)
    quad = 370 - n * b * b / (4 * w)
    result = constant - half_linear**2 / quad
    return {
        "paired_sd_floor": sqrt(floor2),
        "constant": float(constant),
        "half_linear": float(half_linear),
        "quadratic": float(quad),
        "min_sse_saving": float(result),
        "min_percent": float(100 * result / (369 * F(".3585") ** 2)),
    }


def projected(r=0.89, y_sd=0.70, gap_sd=0.358, y_mean=6.92, gap=0.444):
    """Use the larger donor-SD root. Sample SDs, empirical loss denominator n."""
    d = sqrt(gap_sd**2 - (1 - r**2) * y_sd**2)
    donor_sd = r * y_sd + d
    donor_mean = y_mean + gap
    slope = GAP_SLOPE
    loss = (369 / 370) * (
        gap_sd**2 - 2 * slope * d * donor_sd + (slope * donor_sd) ** 2
    )
    loss += (float(adjusted(donor_mean)) - y_mean) ** 2
    oracle = (369 / 370) * gap_sd**2
    return {
        "donor_sd": donor_sd,
        "adjusted": sqrt(loss),
        "best_constant": sqrt(oracle),
        "best_line": sqrt(369 / 370 * (1 - r**2)) * y_sd,
        "gain": 100 * (1 - loss / oracle),
    }


def late(panel):
    _, donor, recipient, *_ = panel
    errors, _ = predict(*panel, None)
    loss = {
        name: errors[name][:, 0] ** 2
        for name in ("displacement", "gap", "regression", "age")
    }
    loss["adjusted"] = (adjusted(donor[:, 0]) - recipient[:, 0]) ** 2
    n = len(donor)
    draws = np.random.default_rng(49007).multinomial(n, np.ones(n) / n, size=10000)
    return {
        "n": n,
        "rmse": {k: np.sqrt(np.mean(v)) for k, v in loss.items()},
        "paired": compare(
            loss, draws, [(k, "adjusted") for k in loss if k != "adjusted"]
        ),
    }


def study(folder, download):
    panel, repeat, flags = load(folder, download)
    return {
        "slope": GAP_SLOPE,
        "expanded": projected(),
        "unchanged_overlap": lower_bound(),
        "late": late(panel),
        "late_reduced": late(tuple(x[~flags.any(1)] for x in panel)),
        "late_reprint": late((*panel[:2], repeat, *panel[3:])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    text = (
        json.dumps(clean(study(a.folder, a.download)), indent=2, allow_nan=False) + "\n"
    )
    path = HERE / "contraction.json"
    if a.check:
        if path.read_text() != text:
            raise SystemExit("Contraction mismatch")
        print("Donor adjustment matched.")
    else:
        path.write_text(text)
