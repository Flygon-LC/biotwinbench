"""Sensitivity of the published Iwaki correlation to shared measurement error."""

import argparse
import json
from math import hypot, sqrt

from .evaluate import HERE, clean
from .overhang import partial


def shared_noise():
    # Sato Tables 1 and 2. The assay CVs do not bound total correlated error.
    x, y = 50678.4, 4744.9
    scale = hypot(356478.1, x) * hypot(31664.2, y)
    residual = x * y * sqrt((1 - 0.40**2) * (1 - 0.24**2))
    covariance = partial() * residual
    threshold = sqrt(covariance / scale)
    return {
        "equal_rms_fraction_to_explain_all": threshold,
        "max_share_if_5pct": (0.05 / threshold) ** 2,
        "max_share_if_10pct": (0.10 / threshold) ** 2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = json.dumps(clean(shared_noise()), indent=2) + "\n"
    out = HERE / "noise.json"
    if parser.parse_args().check:
        if out.read_text() != result:
            raise SystemExit("Noise sensitivity mismatch")
        print("Noise sensitivity matches.")
    else:
        out.write_text(result)
