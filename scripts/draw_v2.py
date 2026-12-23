"""Materialize the post-submission stress tests or regenerate them from the frozen inventory."""

import argparse
from pathlib import Path

from biotwinbench.challenge.twin_v2 import commitment, draw_seed, inventory, serialized

from .build_v2_panel import bodies


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=Path("evals/twin_v2"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    root = args.archive
    lock, packet, _ = commitment(root)
    seed = draw_seed(inventory(root, lock)["files"])
    path = root / "body.json"
    data = serialized({"seed": seed, "cases": bodies(seed, True, args.workers)})
    if args.check:
        if (
            path.read_bytes() != data
            or bodies("development", False, args.workers) != packet["train"]["body"]
        ):
            ap.error("Synthetic cases changed")
    else:
        with path.open("xb") as out:
            out.write(data)
    print(seed)


if __name__ == "__main__":
    main()
