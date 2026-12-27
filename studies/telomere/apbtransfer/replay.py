"""Print the aggregate JSON report using private caches outside the checkout."""

import argparse
import hashlib
import json
from pathlib import Path

from . import evaluate, sources

HERE = Path(__file__).resolve().parent
PLAN = "7075500d635f7319f1f832e1ce6234d72f3142ff835d3a3b3b947a8812487163"


def run(cache, download=False):
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Design changed")
    wu = sources.wu(cache, download)
    perot = sources.perot(cache, download)
    return {"plan_sha256": PLAN, **evaluate.evaluate(*wu, *perot)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.cache, args.download), sort_keys=True, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
