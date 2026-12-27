"""Hold the common correlation fixed when moving to seven additional tissues."""

import argparse
import hashlib
import json
from pathlib import Path

from biotwinbench.simulators.tissue_telomeres import TARGETS

from .evaluate import HERE, clean
from .internal import Panel, score
from .sources import load

EXTERNAL = {
    "Esophagus - Gastroesophageal Junction": "junction",
    "Thyroid": "thyroid",
    "Brain - Cerebellum": "cerebellum",
    "Kidney - Cortex": "kidney",
    "Colon - Sigmoid": "sigmoid",
    "Nerve - Tibial": "nerve",
    "Brain - Hippocampus": "hippocampus",
}


def run(folder):
    train, folds, test, keys = load(folder, with_keys=True)
    held = {
        key: d
        for key, d in zip(keys, test, strict=True)
        if not any(d.eligible(k) for k in TARGETS)
        and any(Panel().sources(d, k) for k in TARGETS)
    }
    first = score(
        train,
        folds,
        [d for d in test if not any(d.eligible(k) for k in TARGETS)],
        stress=True,
    )
    rho = first["rho"]
    train, folds, test, keys = load(folder, labels=EXTERNAL, with_keys=True)
    targets = tuple(EXTERNAL.values())
    panel = Panel(targets, targets, rho)
    overlap = sum(
        key in held and any(panel.sources(d, k) for k in targets)
        for key, d in zip(keys, test, strict=True)
    )
    new = score(train, folds, test, panel=panel, stress=True)
    gains = new["gain_over"]
    useful = bool(
        gains["nuisance"][0] >= 5
        and all(gains[k][1] > 0 for k in ("nuisance", "presence", "single"))
        and sum(v["gain"][0] > 0 for v in new["targets"].values()) >= 4
    )
    return {
        "plan": hashlib.sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest(),
        "original": first,
        "overlap": overlap,
        "additional": new,
        "disjoint": score(
            train,
            folds,
            [d for key, d in zip(keys, test, strict=True) if key not in held],
            panel=panel,
            stress=True,
        ),
        "separate_brain": score(
            train, folds, test, panel=Panel(targets, targets, rho, True), stress=True
        ),
        "multi_passed": useful,
        "shared_passed": bool(
            useful and all(gains[k][1] > 0 for k in ("joint", "nonlinear"))
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(run(args.directory))
    if args.check:
        if result != json.loads((HERE / "transfer.json").read_text()):
            raise SystemExit("Mismatch with the archive")
        print("Seven-tissue transfer replay matches.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
