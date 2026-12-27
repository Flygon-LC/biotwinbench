"""First and subsequent visits of the Prague study."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_continuity as m

from . import sources
from .replay import HERE, normalize, panel

PLAN = "7704b2c01b0eecc83de113daad2f654303b0ff6b24e549f4646f4dd6b90e1c85"


def check(a):
    for i, j, n, avg in [(0, 1, 96, -0.031), (1, 2, 97, -0.101)]:
        d = a[:, j] - a[:, i]
        if np.isfinite(d).sum() != n or abs(np.nanmean(d) - avg) > 0.001:
            raise ValueError("Table 2 mismatch")


def evaluate(a):
    check(a)

    def inspect(t):
        v = t[np.isfinite(t).all(1)]
        return {**panel(t), "order": m.chronology(v, np.arange(len(v)))}

    return {
        "plan": PLAN,
        "first": inspect(a[:, :3]),
        "second": inspect(a[:, 1:4]),
        "overlap": int(np.isfinite(a[:, :4]).all(1).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if sha256((HERE / "THIRD.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Design changed")
    data = sources.prague(sources.verify(args.folder, args.fetch, sources.PRAGUE))
    output = (
        json.dumps(normalize(evaluate(data)), allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    )
    if args.check:
        if output != (HERE / "third.json").read_text():
            raise SystemExit("Prague results changed")
        print("Additional blood results reproduced")
    else:
        print(output, end="")
