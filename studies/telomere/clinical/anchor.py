"""Assess retrospective assay centering with pre-existing markers, no outcome calibration."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from .evaluate import HERE, clean
from .relapse import additional
from .sources import load

PLAN = "2954f33d2fcb7678d39bb141c603d6dd2c44a8c8925b12278482dea03fcc54fb"
METHODS = ("clinical", "rank", "raw", "batch", "other", "mycn")


def estimate(a, b, key, rng=None):
    x = sim.anchor_features(a[:, :7], a[:, 7], key, rng)
    z = sim.anchor_features(b[:, :7], b[:, 7], key, rng)
    return sim.fit(x, a[:, 8], np.ones(len(a))).probability(z)


def check(a, b, ratio):
    w = np.ones(len(b))
    scores = {k: sim.measure(b[:, 8], w, estimate(a, b, k)) for k in METHODS}
    scores["half"] = sim.measure(b[:, 8], w, w * 0.5)
    if ratio:
        scores["cutoff"] = sim.measure(b[:, 8], w, (b[:, 7] > 1).astype(float))
    rng = np.random.default_rng(912)
    risks = []
    for _ in range(2000):
        train = a[rng.integers(len(a), size=len(a))]
        test = b[rng.integers(len(b), size=len(b))]
        if any(np.unique(m[:, 4]).size != 2 for m in [train, test]):
            continue
        errors = [
            np.mean((test[:, 8] - estimate(train, test, k)) ** 2) for k in METHODS
        ]
        risks.append(errors)
    risks = np.array(risks)
    intervals = np.quantile(
        100 * (1 - risks[:, [-1]] / risks[:, :-1]), [0.025, 0.975], axis=0
    )
    target = scores["mycn"]["brier"]
    draws = np.array(
        [np.mean((estimate(a, b, "random", rng) - b[:, 8]) ** 2) for _ in range(999)]
    )
    return {
        "scores": scores,
        "resamples": len(risks),
        "random_tail": (1 + int((draws <= target + 1e-12).sum())) / 1000,
        "comparison": {
            k: {
                "gain": 100 * (1 - target / scores[k]["brier"]),
                "range": intervals[:, i].tolist(),
            }
            for i, k in enumerate(METHODS[:-1])
        },
    }


def run(folder, download=False):
    if sha256((HERE / "ANCHOR.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    us, eu = load(folder, download)
    trimmed, late, _, _ = additional(folder, download)
    us[:, 7] = np.log2(us[:, 7])
    return {
        "plan": PLAN,
        "diagnosis": check(us, eu, True),
        "relapse": check(us, late, True),
        "reverse": check(eu, us, False),
        "same_lab": check(trimmed, late, True),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "anchor.json"
    if args.check:
        if content != path.read_text():
            raise SystemExit("Anchor analysis changed")
        print("Centering controls reproduced.")
    else:
        path.write_text(content)
