"""Replay the longitudinal measurement bounds in a private cache."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_landmark import MODELS, VisitBounds, unlinked
from studies.telomere.landmark.source import PIXELS, read

ROOT = Path(__file__).resolve().parent
if not (ROOT / "PLAN.md").exists():
    ROOT = ROOT / "studies/telomere/landmark"
LOCK = "92061c3dc9baf8150ae5a6bc410bf7f0676d5ad7b3cdf320481a65d9e7517885"


def span(v):
    return [round(float(x) + 0.0, 7) for x in v]


def panel(samples, n, rule, pixels):
    t = pixels / PIXELS
    b = VisitBounds(
        *samples,
        n,
        None if rule == "none" else 10,
        t,
        0.096 if rule == "criterion" else 0.0,
    )
    delta = b.mean()
    if rule == "none":
        independent = unlinked(*samples[1:], n) + np.array([-2 * t, 2 * t])
        np.testing.assert_allclose(delta, independent, atol=1e-7)
    gains = {}
    if n >= 9:
        for k in MODELS:
            if k == "linked":
                continue
            gains[k] = span(b.difference("linked", k))
    shifts = {
        k: span(np.sort(MODELS[k][2] * (MODELS[k][2] - 2 * delta)))
        for k in ["treated", "untreated", "us_difference"]
    }
    return {
        "mean": span(delta),
        "drops": span(b.drops()),
        "drops_over_096": span(b.drops(0.096)),
        "linked_minus": gains,
        "shift_minus_repeat": shifts,
    }


def study(cache, download):
    if sha256((ROOT / "PLAN.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("plan digest")
    visits = read(cache, download)
    result = {
        "plan": LOCK,
        "counts": list(map(len, visits)),
        "means": span([a.mean() for a in visits]),
    }
    for n in [7, 8, 9, 10]:
        o = {}
        for rule in ["none", "increase", "criterion"] if n >= 9 else ["none"]:
            for pixels in [0, 2]:
                o[f"{rule}_{pixels}"] = panel(visits, n, rule, pixels)
        result[str(n)] = o
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--print", action="store_true")
    a = p.parse_args()
    r = study(a.cache, a.download)
    if a.print:
        print(json.dumps(r, indent=2, allow_nan=False))
    elif json.loads((ROOT / "results.json").read_text()) != r:
        raise SystemExit("replay mismatch")
    else:
        print("Verified 39 markers, 16 linkage scenarios and all forecast comparisons.")

    if not a.print:
        from studies.telomere.landmark import linked, shrink, verify

        for name, data in [
            ("order", verify.audit(a.cache, a.download, r)),
            ("linked", linked.study(a.cache, a.download)),
            ("shrink", shrink.study(a.cache)),
        ]:
            if data != json.loads((ROOT / (name + ".json")).read_text()):
                raise SystemExit("mismatch in " + name)
            print("Verified " + name)


if __name__ == "__main__":
    main()
