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
        help="verify study sources and sample matching",
    )
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(__file__).resolve().parent
    if root.name == "rearrangement":
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Keep original data in a private cache outside the project")
    from studies.telomere.rearrangement import (
        audit,
        evaluate,
        match,
        robust,
        sources,
        survival,
        transfer,
    )

    uk, es = sources.load(folder, args.download)
    print("Verified both study inputs", flush=True)
    if args.inputs_only:
        return

    def check(k, d):
        if json.loads((sources.HERE / (k + ".json")).read_text()) != d:
            raise ValueError("Mismatch " + k)
        print("Verified", k, flush=True)

    results = evaluate.study(uk, es)
    check("results", results)
    audit.check(uk, es, results["spain"])
    audit.check(es, uk, results["uk"])
    check("survival", survival.run(uk, es))
    r = robust.run(uk, es)
    check("robust", r)
    audit.check_time(es, r["survival"])
    check("transfer", transfer.run(folder, es))
    check("match", match.run(folder))
    print("Verified second implementations", flush=True)
    from studies.telomere.rearrangement import demo

    if demo.render() != (sources.HERE / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified demo")


if __name__ == "__main__":
    main()
