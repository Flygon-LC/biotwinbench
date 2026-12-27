"""Verify the full growth and cross-marker archive without exporting individual rows."""

import argparse
import subprocess
import sys
from pathlib import Path

STEPS = (
    "reserve.replay",
    "reserve.portability",
    "reserve.bound",
    "reserve.pair",
    "reserve.timing",
    "reserve.clones",
    "reserve.specificity",
    "reserve.center",
    "clocklink.replay",
)


def verify(cache, download):
    for step in STEPS:
        cmd = [sys.executable, "-m", "studies.telomere." + step, str(cache), "--check"]
        if download and step in {
            "reserve.replay",
            "reserve.portability",
            "reserve.clones",
            "clocklink.replay",
        }:
            cmd.append("--download")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    verify(args.cache, args.download)
