"""Recompute the calibration decomposition in exact arithmetic with Python alone."""

import json
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

DIGEST = "9363f0363bc2977903ae4609fc1bba68526694a54421e61bfbdf2d2e9001b6c9"
# Deficits in tenths of a kb from Aubert et al., Table 2, pooled carriers.
PROFILE = [Q(k, 10) for k in (32, 23, 28, 24, 29)]


def parts(errors):
    by_cell = list(zip(*errors, strict=True))
    bias = mean(mean(e) ** 2 for e in by_cell)
    scatter = mean(mean((x - mean(e)) ** 2 for x in e) for e in by_cell)
    direct = mean(mean(x * x for x in e) for e in by_cell)
    paired = mean(mean((a - b) ** 2 for a, b in combinations(e, 2)) for e in by_cell)
    if direct != bias + scatter:
        raise ArithmeticError("variance identity")
    return {"bias": bias, "scatter": scatter, "raw": direct, "pair": paired}


def verify(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("wrong paper")
    rows = ET.fromstring(raw).findall(".//table-wrap")[1].findall(".//tbody/tr")
    before = []
    after = []
    for r in rows:
        td = r.findall("td")
        if len(td) != 14 or not td[4].text or not td[10].text:
            continue
        x = [Q(td[j].text) for j in [6, 8, 10, 12, 4]]
        e = []
        f = []
        for k in range(5):
            e.append(mean(x[j] for j in range(5) if j != k) - x[k])
            f.append(
                PROFILE[k] + mean(x[j] - PROFILE[j] for j in range(5) if j != k) - x[k]
            )
        before.append(e)
        after.append(f)
    a, b = parts(before), parts(after)
    if len(before) != 20 or a["pair"] != b["pair"] or a["scatter"] != b["scatter"]:
        raise ArithmeticError("profile invariant failed")
    return {
        k: {field: str(q) for field, q in values.items()}
        for k, values in [("average", a), ("carrier", b)]
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
