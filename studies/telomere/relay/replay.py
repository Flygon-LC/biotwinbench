"""Read public sources in memory and reconstruct the aggregate comparisons."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_relay as m

from . import sources

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "PRESS": "d1ff8ed9997b4c5b2c2c2c22527b8c8e2ab62978a07235280ac37fd08c87db6f",
    "CHROMOSOME": "d62caa1c016d94ffd32f3be49c481194a8251849ebfb61a7706da3f53a5196bc",
    "SHIFT": "50f2432f5d0c0255a65da90fcebac301b4695d86d241ce7fe9e8911d5d297734",
    "PLAN": "1ca964e3568366bd85ae010e78bfd274845f09d1fc8488847822b87ca9ddbf61",
    "ORGAN": "d2b49f93b26f98c8a13b4f6e5186f50ce7a7f5ab28badd1735cc189ffa5c2ebb",
}


def normalize(obj):
    return json.loads(
        json.dumps(obj, allow_nan=False), parse_float=lambda x: round(float(x), 6)
    )


def reconstruct(base):
    x, dose = sources.cord(base / "gr1_lrg.jpg")
    second, check = sources.cord(base / "gr1.jpg")
    if (
        not np.array_equal(dose, check)
        or not np.array_equal(np.isnan(x), np.isnan(second))
        or np.nanmax(abs(x - second)) > 0.2
    ):
        raise ValueError("Chart readings disagree")
    tests = {}
    for i, day in enumerate((28, 100, 180, 365), start=2):
        valid = np.isfinite(x[:, i])
        cols = [0, 1, i] + ([2] if i > 2 else [])
        result = m.cord_test(x[valid][:, cols], dose[valid], 19771 + i)
        e = m.cord_errors(
            second[valid][:, cols], dose[valid], np.ones(valid.sum()), small=True
        )
        result["render_check_gain"] = m.gain(e["unordered"], e["role"]).item()
        tests[str(day)] = result
    return {
        "days": tests,
        "means": np.nanmean(x, axis=0).tolist(),
        "max_difference": np.nanmax(abs(second - x)),
        "mean_difference": np.nanmean(abs(second - x)),
    }


def build(base):
    for name, digest in DIGESTS.items():
        if sha256((HERE / (name + ".md")).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed design")
    (h, d, r, _, _), _, flags = sources.khan(base)
    khan = np.column_stack((d[:, 0], r[:, 0], h[:, [5, 6, 2, 3, 4]]))
    swiss, err = sources.swiss(base / "swiss.pdf")
    liver = sources.liver(base / "liver.xml")
    ages = sources.swiss_ages(base / "swiss.pdf")
    ch, dup = sources.chromosome(base / "not.jpg")
    actual = {
        "blood": h[:, :2],
        "unflagged": h[~flags.any(1), :2],
        "liver": liver[:, 2:4] + liver[:, 4:5],
    }
    linked = {"blood": khan, "unflagged": khan[~flags.any(1)], "liver": liver}
    return normalize(
        {
            "chromosome": {
                key: m.gap_control(a, 50771 + i)
                for i, (key, a) in enumerate(
                    [
                        ("observed", ch),
                        ("threshold", np.where(ch > 321, ch, 0)),
                        ("duplicates", dup),
                    ]
                )
            },
            "press": {
                "swiss": m.press_limits(swiss, *ages),
                "flat_swiss": m.group_holdout(swiss, 60771),
                **{
                    key: m.linear_holdout(a[:, :2], actual[key])
                    for key, a in linked.items()
                },
            },
            "plans": DIGESTS,
            "bootstrap": m.REPS,
            "cord": reconstruct(base),
            "connector_check": err,
            "shift": {
                "swiss": m.shift_limits(swiss, *ages),
                "reported_age": {
                    key: m.age_test(a, 30771 + i, actual[key])
                    for i, (key, a) in enumerate(linked.items())
                    if key != "liver"
                },
                "checks": {
                    key: m.age_test(a, 30771 + i)
                    for i, (key, a) in enumerate(
                        [
                            ("blood", khan),
                            ("unflagged", khan[~flags.any(1)]),
                            ("liver", liver),
                        ]
                    )
                },
                "gaps": {
                    key: m.gap_stats(a[:, :2], 40771 + i)
                    for i, (key, a) in enumerate(
                        [("swiss", swiss), ("blood", khan), ("liver", liver)]
                    )
                },
            },
            "matches": {
                key: m.matching_test(a, 20771 + i)
                for i, (key, a) in enumerate(
                    [
                        ("swiss", swiss),
                        ("liver", liver),
                        ("blood", khan),
                        ("unflagged", khan[~flags.any(1)]),
                    ]
                )
            },
        }
    )


def verify(folder, fetch=False, write=False):
    report = build(sources.verify(folder, fetch))
    path = HERE / "results.json"
    if write:
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    if report != json.loads(path.read_text()):
        raise ValueError("Result mismatch")
    for key, t in report["cord"]["days"].items():
        print(
            "Day",
            key,
            t["n"],
            "pairs",
            t["gain"],
            t["bootstrap"],
            t["ties_or_better"],
            "/",
            t["assignments"],
            t["passed"],
        )
    for key, t in report["matches"].items():
        print(key, t["n"], "pairs", t["rmse"]["rule"], t.get("passed", "without ages"))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    verify(args.folder, args.fetch, args.write)
