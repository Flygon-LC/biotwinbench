"""Replay the TERRA and junction tests and sensitivity checks."""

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
    if root.name == "terra" and root.parent.name == "telomere":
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
                "studies.telomere.terra." + name,
                *params,
            ],
            check=True,
            cwd=root,
            env=env,
        )

    run("evaluate", folder, "--check", *(["--download"] if args.download else []))
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [
            pool.submit(
                run,
                name,
                folder,
                "--check",
                *(
                    ["--download"]
                    if args.download and name in ("second", "lines")
                    else []
                ),
            )
            for name in (
                "insertions",
                "reserve",
                "robust",
                "rotation",
                "families",
                "second",
                "lines",
            )
        ]
        run("audit", folder)
        for task in tasks:
            task.result()
    run("line_audit", folder, "--check")
    run("lung", folder, "--check", *(["--download"] if args.download else []))
    run("demo", "--check")


if __name__ == "__main__":
    main()
