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
    if root.name == "chromatin" and (root / "sources.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")
    from studies.telomere.chromatin import distance, evaluate, power, sources

    files, ends = sources.fetch(folder, args.download)
    here = Path(sources.__file__).parent
    print("Verified public tables and assembly ends", flush=True)
    if args.inputs_only:
        return
    data = [sources.read_set(folder, files, ends, d) for d in (0, 1000, 2000)]
    actual = evaluate.run(data[0])
    if not matches(actual, json.loads((here / "results.json").read_text())):
        raise ValueError("Score mismatch")
    if not matches(
        distance.run(data), json.loads((here / "distance.json").read_text())
    ):
        raise ValueError("Transfer mismatch")
    print(
        "Verified both panels, all three outcomes, two coverage thresholds, refits and reference transfer"
    )
    if not matches(power.run(data), json.loads((here / "power.json").read_text())):
        raise ValueError("Site-selection check differs")
    print("Verified matched sites and random controls")
    from studies.telomere.chromatin import demo

    if demo.render() != (here / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified offline demo")


if __name__ == "__main__":
    main()
