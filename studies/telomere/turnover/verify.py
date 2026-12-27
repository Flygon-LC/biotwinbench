"""Recompute all aggregates from local or downloaded publications."""

import argparse

from . import replay, view


def verify(folder, fetch=False):
    result = replay.verify(folder, fetch)
    view.check()
    print("All aggregate values and the offline demo agree.")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    verify(args.folder, args.fetch)
