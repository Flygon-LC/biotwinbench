"""Exact scrambled-order benchmark checked against 24 orders per study series."""

from hashlib import sha256
from statistics import mean

from . import check_order, order, target
from .sources import HERE, NAMES, read

PLAN = "971c39816209825da613beddb7d2a0997ad2162cf5bc1d94cefbfd48d613db35"


def score(panels, labels):
    rows = {
        k: check_order.check(zip(p[2].tolist(), p[5].tolist(), strict=True), True)
        for k, p in zip(labels, panels, strict=True)
    }
    return {
        "metrics": rows,
        "average": {
            k: mean(z[k]["shuffle_gain_pct"] for z in rows.values())
            for k in ("shared", "separate")
        },
    }


def run(folder, download=False):
    if sha256((HERE / "PLACEBO.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    data = read(folder, download)
    return {
        "plan": PLAN,
        "sweden": score([target.rows(data, j) for j in range(9)], NAMES),
        "california": score(order.rancho(folder, download), order.PHYSICAL),
    }
