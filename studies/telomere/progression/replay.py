"""Replay the clinical and enzyme studies. Large RNA matrix used only in full mode."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--full",
        action="store_true",
        help="Includes 1.88 GB gene file and censored follow-up analysis",
    )
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    if root.name == "progression" and root.parent.name == "telomere":
        root = root.parents[2]
    folder = args.folder.resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside the repository or bundle")
    if os.name == "posix":
        os.umask(0o077)

    def run(name, *params):
        env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "studies.telomere.progression." + name,
                *params,
            ],
            check=True,
            cwd=root,
            env=env,
        )

    for name in ["assay", "evaluate"] + (["bridge", "followup"] if args.full else []):
        run(name, folder, "--check", *(["--download"] if args.download else []))
    if args.audit:
        run("audit", folder)
    run("demo", "--check")


if __name__ == "__main__":
    main()
