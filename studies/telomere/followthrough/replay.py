"""Check the complete study and the extra solver, keeping public inputs private."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    if root.name == "followthrough" and root.parent.name == "telomere":
        root = root.parents[2]
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Keep inputs outside the study tree")
    if os.name == "posix":
        os.umask(0o077)

    def run(mod):
        options = [] if mod == "demo" else [folder]
        if mod != "audit":
            options.append("--check")
        if args.download and mod in ["evaluate", "family"]:
            options.append("--download")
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
                "studies.telomere.followthrough." + mod,
                *options,
            ],
            cwd=root,
            check=True,
            env=env,
        )

    run("evaluate")
    run("family")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, ["balance", "units", "pairs", "audit"]))
    run("demo")


if __name__ == "__main__":
    main()
