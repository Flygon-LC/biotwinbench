"""Transfer an age-adjusted paired assay coefficient, separately from recovery."""

import argparse
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_recovery import conditional_link, predict

from .evaluate import HERE, clean, comparison, load

LOCK = "c88c96142ad14d0009e2114fe6488818e2646e34f4ac0277da1d3b9a1344b4ce"


def partial(r=0.38, x=-0.40, y=-0.24):
    return (r - x * y) / sqrt((1 - x * x) * (1 - y * y))


def assess(data, tissue, quadratic, opposite=False):
    right = data[:, 3] == 1
    start, other = (13, 15) if tissue == "blood" else (15, 13)
    total, y = data[:, start : start + 2].T
    c = data[:, :12]
    different = data[:, other]
    x = np.column_stack([c, different])
    w = partial()
    base, fixed, subs = conditional_link(x, y, total, right, w, quadratic, opposite)
    free = predict(np.column_stack([x, total]), y, quadratic, right, opposite)[0]
    matched = conditional_link(c, y, total, right, w, quadratic, opposite)[1]
    alternate = conditional_link(c, y, different, right, w, quadratic, opposite)[1]
    errors = {
        k: (p - y) ** 2
        for k, p in [
            ("base", base),
            ("fixed", fixed),
            ("free", free),
            ("matched", matched),
            ("alternate", alternate),
        ]
    }
    pairs = {
        "fixed": ("base", "fixed"),
        "free": ("base", "free"),
        "advantage": ("free", "fixed"),
        "specific": ("alternate", "matched"),
    }
    if subs is not None:
        errors["substitute"] = subs
        pairs["swap"] = ("substitute", "fixed")
    return {
        "rmse": {k: sqrt(v.mean()) for k, v in errors.items()},
        "tests": {
            k: comparison(errors[m], errors[n], right) for k, (m, n) in pairs.items()
        },
    }


def study(data):
    if sha256((HERE / "OVERHANG.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Check assay design")
    w = partial()
    result = {
        "protocol": LOCK,
        "coefficient": w,
        "rank_diagnostic_gain": 100 * (2 * w * 0.406 - w * w),
    }
    for tissue in ("blood", "liver"):
        checks = []
        advantages = []
        block = {}
        for family, quadratic in [("linear", False), ("quadratic", True)]:
            trial = assess(data, tissue, quadratic)
            stress = assess(data, tissue, quadratic, True)
            block[family] = {"person": trial, "procedure": stress}
            tests = trial["tests"]
            for entry in ("fixed", "free"):
                test = tests[entry]
                checks.extend(
                    [
                        test["gain"] >= 5,
                        test["interval"][0] > 0,
                        min(test["left"], test["right"]) > 0,
                    ]
                )
                s = stress["tests"][entry]
                checks.append(min(s["left"], s["right"]) > 0)
            checks.extend([tests["swap"]["gain"] > 0, tests["specific"]["gain"] > 0])
            advantages.append(tests["advantage"]["interval"][0] > 0)
        result[tissue] = {
            **block,
            "signal": all(checks),
            "superiority": all(checks + advantages),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (
        json.dumps(clean(study(load(args.folder))), indent=2, allow_nan=False) + "\n"
    )
    out = HERE / "overhang.json"
    if args.check:
        if out.read_text() != result:
            raise SystemExit("Assay replay mismatch")
        print("Assay transfer matches.")
    else:
        out.write_text(result)
