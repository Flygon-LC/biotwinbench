"""Compare the standalone paired scorer with the published data and NumPy analysis."""

import argparse
import json
from pathlib import Path

from .replicate import frozen, score
from .sources import ARMS, HERE, TABLES, read_table
from .transfer import load


def check(directory):
    _, ranks, ids, _ = load(directory)
    if frozen() != {
        ARMS[i][3:]: row for i, row in zip(ids, ranks.tolist(), strict=True)
    }:
        raise ValueError("Reference changed")
    f, t = [read_table(directory / n) for n in TABLES]
    arms = list(frozen())
    pairs = [
        {
            label: [[d[k]["chr" + a][1], d[k]["chr" + a][0]] for a in arms]
            for label, d in (("fibroblast", f), ("ipsc", t))
        }
        for k in t
    ]
    result = score({"arms": arms, "pairs": pairs})
    archive = json.loads((HERE / "paired.json").read_text())["checks"]["main"]
    if (
        result["included"] != 6
        or result["positive"] != archive["wins"]
        or abs(archive["gap"] - result["mean_gap"]) > 1e-7
        or any(abs(archive[k] - result[k]) > 1e-7 for k in ("fibroblast", "ipsc"))
    ):
        raise ValueError("Independent paired check failed")
    print("Standalone rank check matches six original pairs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true", help="Run verification (default)")
    check(p.parse_args().directory)
