"""Rebuild the complete unranked report from the pinned public inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import panels, physical
from .extra import array_profile, direct_checks, filter_test
from .horizon import horizon
from .sources import PHYSICAL, checked, external, sturm
from .specificity import controls

ARCHIVE = Path(__file__).with_name("results.json")
STUDIES = {
    "GSE63577": ["HFF", "MRC_5"],
    "GSE175533": ["WI38"],
    "GSE41714": ["GSE41714"],
}


def summarize(expression, direct):
    """Equal weight for series in each study and for panels within series."""
    out = {}
    for study, names in STUDIES.items():
        out[study] = {}
        for mode in ("full", "missing"):
            scores = {}
            for method in expression[names[0]][mode]:
                rows = [expression[name][mode][method] for name in names]
                ratios = []
                for name, row in zip(names, rows, strict=True):
                    base = expression[name][mode]["own"]["by_panel"]
                    ratios.extend([v / base[k] for k, v in row["by_panel"].items()])
                scores[method] = {
                    "mse": np.mean([r["mse"] for r in rows]),
                    "first": np.mean([r["first"] for r in rows]),
                    "mean_ratio_to_own": np.mean(ratios),
                }
                if method in direct[names[0]][mode]:
                    scores[method]["direct_mse"] = np.mean(
                        [direct[n][mode][method] for n in names]
                    )
            out[study][mode] = scores
    return out


def sensitivity(scores, control):
    """How much does omitting one line from the average move the comparison?"""
    base = scores[control]["by_line"]
    changes = {}
    for name, result in scores.items():
        differences = np.array([result["by_line"][k] - v for k, v in base.items()])
        changes[name] = {
            "improved": int((differences < 0).sum()),
            "omit_one_mse_difference": {
                line: np.delete(differences, j).mean() for j, line in enumerate(base)
            },
        }
    return changes


def run(folder, download=False):
    folder.mkdir(parents=True, exist_ok=True)
    checked(folder, download)
    train = sturm(folder)
    ext = external(folder) | {"GSE41714": array_profile(folder, download)}
    expression = panels(train, ext, extended=True)
    direct = direct_checks(train, ext)
    # GEO labels WI-38 PDL46 as TP6 and PDL45 as TP7. Keep both orderings.
    by_time = ext["WI38"].copy()
    by_time[5], by_time[6] = by_time[6], by_time[5]
    alternative = panels(train, {"WI38": by_time}, extended=True)["WI38"]
    primary = {k: physical(train, j) for j, k in enumerate(PHYSICAL)}
    ranges = {"1-4": horizon(train, (1, 4)), "5-9": horizon(train, (5, 9))}
    for data in primary.values():
        data["vs_own"] = sensitivity(data["scores"], "own")
    for data in ranges.values():
        data["vs_history"] = sensitivity(data["all"]["scores"], "history")
    return {
        "specificity": controls(folder, train),
        "physical": primary,
        "filter": filter_test(sturm(folder, True)),
        "horizon": ranges,
        "external": summarize(expression, direct),
        "by_series": expression,
        "wi38_geo_order": alternative,
        "origins": {k: len(v) - 3 for k, v in ext.items()},
        "direct": direct,
    }


def compare(actual, expected, path="report"):
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError("Length mismatch at " + path)
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{path}[{i}]")
    elif expected is None or isinstance(expected, str):
        if actual != expected:
            raise ValueError("Value mismatch at " + path)
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Inventory mismatch at " + path)
        for name, x in expected.items():
            compare(actual[name], x, path + "." + name)
    else:
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10, err_msg=path
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local source cache outside checkout")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outcome = run(args.folder, args.download)
    if args.check:
        compare(outcome, json.loads(ARCHIVE.read_text()))
        print("Matched all TeloBench dynamics results")
    else:
        print(json.dumps(outcome, indent=2, allow_nan=False))
