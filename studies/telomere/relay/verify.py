"""Check source hashes, both scores and bounds, and the offline explorer."""

import argparse

from . import replay, view


def verify(folder, fetch=False):
    report = replay.verify(folder, fetch)
    view.check()
    print("Swiss age-line MSE bound (%)", report["press"]["swiss"]["percent_floor"])
    print(
        "Khan shift versus fitted group offset (%)",
        report["press"]["blood"]["shift_vs_learned"],
    )
    print("All scores, sensitivity checks and demo reproduced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.fetch)
