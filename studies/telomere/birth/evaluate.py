"""Reproduce the exploratory two-tissue birth comparison from open sources."""

import argparse
import hashlib
import io
import json
from math import atanh, sqrt, tanh
from pathlib import Path
from statistics import NormalDist
from urllib.request import urlopen

import numpy as np

from biotwinbench.simulators.telomere_birth import birth_score
from studies.telomere.longitudinal import wash

from .subsets import bounds, panel

HERE = Path(__file__).resolve().parent
PLAN = "b16a4e4d81718a7e9ccade4a7eb7735e556eb48a98a78179f2d93f11b89bd60a"
PDF = "e19d500102b42e3fa50865cec9c21285dbb4f5cc1a241ef32285a48ba1cd57d6"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7808927.1/PMC7808927.1.pdf"
M = 242


def read_panel(folder, download):
    from pypdf import PdfReader

    path = folder / "PMC7808927.1.pdf"
    if download and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != PDF:
            raise ValueError("Source changed")
        path.write_bytes(blob)
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != PDF:
        raise ValueError("Paper mismatch")
    return panel(PdfReader(io.BytesIO(blob)).pages[4].get_contents().get_data())


def partial_floor(ah, bl):
    """Minimum extra fraction of remaining linear variance, even without panel A."""
    return max(0.0, (bl**2 - ah**2) / (1 - ah**2))


def compare(c_range, k, d, rounding=0.005):
    """Conservative ranges. Retain dependence on c through interval subdivision.

    For these positive inputs r(link,Y) decreases in a and rises in b and c.
    Compute enclosures inside each interval, never just sample the grid.
    The looser bounds include impossible correlation triples.
    """
    lo, hi = c_range
    al, ah = 0.56 - rounding, 0.56 + rounding
    bl, bh = 0.60 - rounding, 0.60 + rounding
    if not (
        0.3 <= lo <= hi <= 1 and 0 <= rounding <= 0.02 and 0 < k <= 0.2 and 0 < d <= 1
    ):
        raise ValueError("Outside monotonicity domain")
    grid = np.linspace(lo, hi, 10001)
    L, H = grid[:-1], grid[1:]
    vmin, vmax = 1 - ah**2, 1 - al**2
    umin, umax = bl - ah * H, bh - al * L
    # r(link,Y)=(c+k*(b-ac))/sqrt(1+k^2*(1-a^2)).
    # Derivative in a has sign k*a*(c+k*b)-c*(1+k^2), negative here.
    rmin = (L + k * (bl - ah * L)) / sqrt(1 + k * k * vmin)
    rmax = (H + k * (bh - al * H)) / sqrt(1 + k * k * vmax)
    rmin = np.minimum(1.0, rmin)
    rmax = np.minimum(1.0, rmax)
    gmin = 2 * k * umin - k * k * vmax
    gmax = 2 * k * umax - k * k * vmin

    def span(left, right):
        return [float(np.min(left)), float(np.max(right))]

    def ratio(left, right, bottom, top):
        return span(
            np.minimum(left / bottom, left / top),
            np.maximum(right / bottom, right / top),
        )

    # An independent surrogate for the residual has zero covariance with Y.
    # Jointly optimized score equals sqrt(c^2 + (b-ac)^2/(1-a^2)).
    # It contains this fixed direction and therefore weakly dominates.
    best_hi = np.minimum(1.0, np.sqrt(H**2 + umax**2 / vmin))
    result = {
        "r_gain_vs_joint_oracle": [float(min(0.0, np.min(rmin - best_hi))), 0.0],
        "possible_c": list(c_range),
        "r_gain_vs_cord": span(rmin - H, rmax - L),
        "r_gain_vs_placenta": span(rmin - bh, rmax - bl),
        "r_gain_vs_mean": span(
            rmin - (H + bh) / sqrt(2 + 2 * al), rmax - (L + bl) / sqrt(2 + 2 * ah)
        ),
        "r_gain_vs_independent_surrogate": span(
            rmin - H / sqrt(1 + k * k * vmin), rmax - L / sqrt(1 + k * k * vmax)
        ),
        "refit_partial_r2_floor": partial_floor(ah, bl),
        "standard_mse_saved_vs_transferred_cord": span(gmin, gmax),
        "standard_mse_saved_vs_optimal_cord": span(
            gmin - np.maximum((d - L) ** 2, (d - H) ** 2),
            gmax - np.maximum(0, np.maximum(d - H, L - d)) ** 2,
        ),
    }
    if hi < 1:
        result.update(
            {
                "residual_fraction_saved_after_rescaling": ratio(
                    rmin**2 - H**2, rmax**2 - L**2, 1 - H**2, 1 - L**2
                ),
                "oracle_addon_fraction_saved": ratio(gmin, gmax, 1 - H**2, 1 - L**2),
                "surplus_b_to_erase_lower_guarantee": float(
                    min(umin - H * (sqrt(1 + k * k * vmax) - 1) / k)
                ),
            }
        )
    return result


def static_explanation(interval, tolerance=0.005):
    """Can one latent state with three independent noise terms fit every case?

    Squared loadings for cord, placenta and follow-up must be ac/b, ab/c
    and bc/a. Bound them with the adverse endpoints. Uses outcome summaries.
    """
    l, h = interval
    al, ah = 0.56 - tolerance, 0.56 + tolerance
    bl, bh = 0.60 - tolerance, 0.60 + tolerance
    limits = {
        "cord": [al * l / bh, ah * h / bl],
        "placenta": [al * bl / h, ah * bh / l],
        "followup": [bl * l / ah, bh * h / al],
    }
    return {
        "squared_loadings": limits,
        "covers_entire_box": bool(
            all(0 <= low <= high <= 1 for low, high in limits.values())
        ),
    }


def null_tail(r2, n):
    """Two-sided null tail for a partial r with one adjustment, Gaussian iid.

    Density on r proportional to (1-r^2)^((n-5)/2). Integrate on [0,1].
    """
    nodes, weights = np.polynomial.legendre.leggauss(96)

    def tail(start):
        r = start + (nodes + 1) * (1 - start) / 2
        return float((1 - start) * (weights @ ((1 - r * r) ** ((n - 5) / 2))))

    return tail(sqrt(r2)) / tail(0)


def research(folder, download=False):
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    xy, histogram, check_b = read_panel(folder, download)
    data = wash.load(folder, download)
    x = data.baseline[:, 7]
    d = float(np.corrcoef(np.exp(x), np.exp(x + data.change[:, 0]))[0, 1])
    rho = json.loads((HERE.parent / "tissues/internal.json").read_text())["main"]["rho"]
    if rho != 0.168531 or len(x) != 535:
        raise ValueError("Slope source mismatch")
    k = birth_score(0.0, 1.0, 0.56, rho)
    interval = bounds(xy, M, 0.05)
    # Separate approximate simultaneous 95% ranges on a and b, no c assumption.
    z = NormalDist().inv_cdf(0.9875) / sqrt(M - 3)
    ah = tanh(atanh(0.565) + z)
    bl = tanh(atanh(0.595) - z)
    return {
        "plan": PLAN,
        "source": PDF,
        "panel_n": len(xy),
        "common_n": M,
        "birth_weight": k,
        "wash_weight": d,
        "check_b_r": check_b,
        "panel_r": float(np.corrcoef(xy.T)[0, 1]),
        "main": compare(interval, k, d),
        "static": static_explanation(interval),
        "grouped": compare(bounds(xy, M, 0.05, histogram), k, d),
        "grouped_counts": list(map(int, histogram[1])),
        "partial_null_tail_upper": {
            str(n): null_tail(partial_floor(0.565, 0.595), n) for n in (M, 50)
        },
        "extra_rounding": compare(interval, k, d, 0.01),
        "plot_stress": compare(bounds(xy, M, 0.5), k, d),
        "sampling_sensitivity": {
            "a_high": ah,
            "b_low": bl,
            "population_floor": partial_floor(ah, bl),
        },
    }


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float):
        return round(float(x), 8)
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = (
        json.dumps(
            clean(research(args.folder, args.download)), allow_nan=False, indent=2
        )
        + "\n"
    )
    path = HERE / "results.json"
    if args.check:
        if out != path.read_text():
            raise SystemExit("Birth replay mismatch")
        print("Birth summary bounds matched.")
    else:
        path.write_text(out)
