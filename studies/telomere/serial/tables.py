"""Export only noncentral second moments from two public CRELES subsets."""

import argparse
import json
from pathlib import Path

import numpy as np

from .region import CHANNELS, NETS, panel, residualize
from .sources import HERE


def build(directory):
    values, region = panel(directory)
    train, test = residualize(values, np.flatnonzero(~region), np.flatnonzero(region))
    archive = json.loads((HERE / "region.json").read_text())
    if any(archive["penalties"][key] != 0.01 for key in NETS):
        raise ValueError("Different penalties")
    out = {"channels": CHANNELS, "penalty": 0.01, "presets": NETS}
    for label, (x, d) in (("train", train), ("test", test)):
        if len(x) != archive[label]:
            raise ValueError("Membership changed")
        out[label] = {
            k: (a.T @ a / len(a)).round(10).tolist()
            for k, a in (("start", x), ("later", x + d), ("change", d))
        }
    out["test"]["other_start_ts_change"] = (
        (test[0][:, 1:].T @ test[1][:, 0] / len(test[0])).round(10).tolist()
    )
    return json.dumps(out, allow_nan=False, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = build(args.directory)
    target = HERE / "tables.json"
    if args.check:
        if target.read_text() != content:
            raise SystemExit("Moments changed")
        print("All six tables and seven target moments match.")
    else:
        target.write_text(content)
