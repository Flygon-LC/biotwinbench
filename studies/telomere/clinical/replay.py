"""Recompute aggregate results from a private local copy of the public study files."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, help="Private study input cache, outside the checkout"
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public study files with checksum verification",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Main assay and mortality tests only, using two public tables",
    )
    p.add_argument(
        "--audit", action="store_true", help="Cross-check with SciPy after replay"
    )
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    if root.name == "clinical" and root.parent.name == "telomere":
        root = root.parents[2]
    if os.name == "posix":
        os.umask(0o077)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }

    def call(module, *extra):
        subprocess.run(
            [sys.executable, "-B", "-m", "studies.telomere.clinical." + module, *extra],
            check=True,
            cwd=root,
            env=env,
        )

    folder = str(args.directory.resolve())
    for part in (
        ["evaluate"]
        if args.quick
        else [
            "evaluate",
            "rna",
            "relapse",
            "anchor",
            "landmark",
            "routes",
            "overlap",
            "cutoff",
        ]
    ):
        call(part, folder, "--check", *(["--download"] if args.download else []))
    if args.audit:
        call("audit", folder)
    call("demo", "--check")


if __name__ == "__main__":
    main()
