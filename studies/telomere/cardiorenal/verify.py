"""Verify every aggregate from the original public files. No participant output."""

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from . import replay, view

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    args = p.parse_args()
    view.check()
    replay.verify(args.cache, args.fetch, args.jobs)
    print("Public sources, all scores, marrow comparison and offline demo agree.")
