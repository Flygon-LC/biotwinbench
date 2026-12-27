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
    if root.name == "divisions" and (root / "sources.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")
    from studies.telomere.divisions import audit, demo, evaluate, shift, sources

    data = sources.load(folder, args.download)
    here = Path(sources.__file__).parent
    print("Verified five CLLmap sources and sample mapping", flush=True)
    if args.inputs_only:
        return
    point = {key: evaluate.evaluate(g) for key, g in data.items()}
    print("Rebuilt original models and participant refits", flush=True)
    other = shift.run(data)
    for name, values in [("results", point), ("shift", other)]:
        if json.loads((here / (name + ".json")).read_text()) != values:
            raise ValueError("Mismatch " + name)
        print("Verified", name, flush=True)
    for k, groups in data.items():
        audit.check(groups, point[k], other[k])
    if demo.render() != (here / "demo.html").read_text():
        raise ValueError("Demo differs")
    print("Verified explicit fits, adjusted slopes and offline demo")


if __name__ == "__main__":
    main()
