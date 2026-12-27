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
    if root.name == "respiratory":
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Keep original data in a private cache outside the project")
    from studies.telomere.respiratory import (
        audit,
        checks,
        comet,
        evaluate,
        lung,
    )
    from studies.telomere.respiratory import sources as s

    s.fetch(folder, args.download)
    raw = {k: s.load(folder, k) for k in s.ARRAY}
    blood = {k: s.study(v) for k, v in raw.items()}
    print("Verified baseline blood studies", flush=True)
    centers, extra = lung.load(folder, args.download, True)
    print("Verified lung centers", flush=True)
    change = comet.run(folder, blood["28042"], args.download)
    print("Verified longitudinal sources", flush=True)
    if args.inputs_only:
        return

    def compare(key, value):
        if value != json.loads((s.HERE / (key + ".json")).read_text()):
            raise ValueError("Mismatch in " + key)
        print("Verified", key, flush=True)

    compare("comet", change)
    results = evaluate.run(raw)
    audit.check(blood, results)
    compare("results", results)
    compare("lung", lung.run(blood["28042"], centers))
    compare("checks", checks.run(blood, centers, extra))
    from studies.telomere.respiratory import demo

    if demo.render() != (s.HERE / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified demo")


if __name__ == "__main__":
    main()
