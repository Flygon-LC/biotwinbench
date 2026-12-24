"""Rules shared by collection and the independent, standard-library replay."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNT = 5
CAP = 2048
TIMEOUT = 240


def parse(text):
    raw = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.IGNORECASE | re.DOTALL)
    if fence:
        raw = fence.group(1)
    rows = json.loads(raw)
    if type(rows) != list or len(rows) != 6:
        raise ValueError("expected six rows")
    for row in rows:
        if (
            type(row) != list
            or len(row) != 4
            or any(type(x) != int or x < 0 or x > 100 for x in row)
            or sum(row) == 0
        ):
            raise ValueError("invalid weights")
    return rows


def average(v):
    return math.fsum(v) / len(v)


def score(weights, covs):
    """Return the 24 endpoint scores in cycle, condition, signal, minute order."""
    cells = []
    for cycle in covs:
        if len(cycle) != 6 or len(weights) != 6:
            raise ValueError("six tasks required")
        for task, row in zip(cycle, weights):
            w = [x / sum(row) for x in row]
            if len(task) != 2:
                raise ValueError("two minutes required")
            for c in task:
                loss = math.fsum(
                    vi * vj * c[i][j]
                    for i, vi in enumerate(w)
                    for j, vj in enumerate(w)
                )
                if not (c[0][0] > 0 and math.isfinite(loss) and loss >= 0):
                    raise ValueError("invalid MSE")
                cells.append(100 / (1 + loss / c[0][0]))
    if len(cells) != 24:
        raise ValueError("two cycles required")
    return cells
