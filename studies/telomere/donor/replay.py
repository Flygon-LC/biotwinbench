"""Verify source digests, rebuild the study and compare all aggregate numbers."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--inputs-only",
        action="store_true",
        help="verify study sources and curve extraction",
    )
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(__file__).resolve().parent
    if root.name == "donor" and (root / "sources.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")
    from studies.telomere.donor import demo, evaluate, sources

    data = sources.load(folder, args.download)
    here = Path(sources.__file__).parent
    print("Verified four public article files, 16 curves and risk tables")
    if args.inputs_only:
        return
    actual = json.loads(json.dumps(evaluate.run(data), allow_nan=False))
    if actual != json.loads((here / "results.json").read_text()):
        raise ValueError("Score mismatch")
    print("Verified both outcomes, all horizons, uncertainty and missing follow-up")
    if demo.render() != (here / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified offline demo")


if __name__ == "__main__":
    main()
