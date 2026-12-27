"""Verify source digests, rebuild the study and compare all aggregate numbers."""

import argparse
import json
import os
import sys
from pathlib import Path


def matches(x, y):
    """Permit floating-point roundoff only, preserving integer counts and the schema."""
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(matches(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(
            matches(a, b) for a, b in zip(x, y, strict=True)
        )
    if isinstance(x, float):
        return abs(x - y) < 1e-10
    return x == y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--inputs-only",
        action="store_true",
        help="verify study sources and sample coverage",
    )
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(__file__).resolve().parent
    if root.name == "redistribution" and (root / "sources.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")
    from fractions import Fraction

    from studies.telomere.redistribution import (
        calibration,
        certificate,
        check_curve,
        contrast,
        evaluate,
        sources,
        tradeoff,
        window,
    )

    here = sources.HERE
    if args.inputs_only:
        sources.fetch(folder, args.download)
        print("Matched six pinned inputs")
        return
    data = sources.load(folder, args.download)
    print("Verified all six source files", flush=True)

    def compare(file, r):
        if not matches(r, json.loads((here / (file + ".json")).read_text())):
            raise ValueError(file + " differs")
        print("Verified", file, flush=True)

    compare("results", evaluate.run(data))
    compare("contrast", contrast.run(data, folder))
    compare("window", window.run(data, folder))
    compare("calibration", calibration.run(data, folder))
    exact = certificate.run(folder)
    compare("certificate", exact)
    trade = tradeoff.run(folder)
    compare("tradeoff", trade)
    raw = check_curve.records(folder / "twin.csv", True)
    for label, rows in [("to_blot", raw), ("to_qpcr", [v[2:] + v[:2] for v in raw])]:
        basic = check_curve.analyze(rows)
        if basic["ratio"] != Fraction(
            trade[label]["exact_bound"]
        ) or check_curve.analyze(rows, True)["ratio"] != Fraction(
            exact[label]["offset"]["ratio"]
        ):
            raise ValueError("Exact methods disagree")
    print("Independent standard-library verification passed")
    from studies.telomere.redistribution import demo

    if demo.render() != (here / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified offline demo")


if __name__ == "__main__":
    main()
