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
    if root.name == "boundary" and (root / "sources.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")
    from studies.telomere.boundary import demo, evaluate, reference, sources, transfer

    data = sources.load(folder, args.download)
    here = Path(sources.__file__).parent
    paths = reference.get_inputs(folder, args.download)
    print("Verified 148 mapped sources and three reference inputs")
    if args.inputs_only:
        return
    actual = evaluate.run(data)
    if not matches(actual, json.loads((here / "results.json").read_text())):
        raise ValueError("Score mismatch")
    if not matches(
        transfer.run(data, paths), json.loads((here / "transfer.json").read_text())
    ):
        raise ValueError("Transfer mismatch")
    print(
        "Verified both panels, all three outcomes, two coverage thresholds, refits and reference transfer"
    )
    if demo.render() != (here / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified offline demo")


if __name__ == "__main__":
    main()
