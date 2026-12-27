"""Rebuild aggregate scores and verify the offline explorer."""

import argparse

from . import replay, view


def verify(folder, fetch=False):
    report = replay.verify(folder, fetch)
    view.check()
    for key in ("belgium", "sande"):
        d = report["bounds"]["differences"][key]
        p = d["age_neighbors"]
        print(
            key,
            "wins",
            p["wins"],
            "/",
            p["pairs"],
            "under age ties",
            p["tie_order_wins"],
            "centered gain (%)",
            d["full"]["gain"],
        )
    print("All aggregate scores, checks and demo reproduced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.fetch)
