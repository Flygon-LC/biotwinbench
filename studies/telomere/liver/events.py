"""Follow-up analysis with one score per death."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_liver import NoComparisons, RiskSets

from .host import HERE, clean, read

PLAN = "6d3510e43aca020706f83df2f526aa7e19a28167193cd8cda0ae29f5530a8d88"


def diff(result):
    return {
        k + " vs " + j: result[j] - result[k]
        for k, others in {
            "nearby": ("clinical", "tumor", "reference", "telomere", "joint"),
            "linked": ("clinical",),
            "joint": ("clinical",),
            "continuous": ("clinical",),
        }.items()
        for j in others
    }


def analyze(folder):
    if sha256((HERE / "EVENTS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, c, _ = read(folder)
    use = a.time > 6
    h = RiskSets(a.select(use), c[use])
    main = h.score()
    tuned = h.score(tune=True)
    rng = np.random.default_rng(8203)
    n = len(h.groups)
    draws = []
    for counts in rng.multinomial(n, np.full(n, 1 / n), size=1000):
        try:
            draws.append(diff(h.score(counts)["event"]))
        except NoComparisons:
            continue
    if len(draws) < 950:
        raise ValueError("Too few draws")
    bounds = {
        k: np.quantile([v[k] for v in draws], [0.025, 0.975]).tolist() for k in draws[0]
    }
    check = [diff(z[q]) for z in [main, tuned] for q in ["event", "plate"]]
    met = all(
        min(bounds[k][0], *[v[k] for v in check]) > 0
        for k in (
            "nearby vs " + r for r in ("clinical", "tumor", "reference", "telomere")
        )
    )
    return clean(
        {
            "plan": PLAN,
            "events": len(h.event),
            "plates": len(set(h.plates)),
            "main": main,
            "tuned": tuned,
            "gains": check[0],
            "valid": len(draws),
            "bounds": bounds,
            "met": bool(met),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = HERE / "events.json"
    payload = json.dumps(analyze(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if out.read_text() != payload:
            raise ValueError("Event scores changed")
        print("Event analysis and refits reproduced.")
    else:
        out.write_text(payload)
