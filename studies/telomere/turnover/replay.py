"""Rebuild every score in this exploratory, unranked study from public figures."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import alter, biegler, ceiling, changes, diagnostics, history, sources

HERE = Path(__file__).resolve().parent
PLANS = {
    "CEILING.md": "a5d36f6a2305e85f1d6a483a99947ab9739e30dca0e23abb2022e8a050b03e20",
    "HISTORY.md": "e7613b3abcb1dbee4b9c3f7f2d0896e1102e329c2d53b5e584c36033eeb699d7",
    "PLAN.md": "a142a2b696c9167199f589c3d331c164ab450a5816d3e7bf891abca8a896d990",
    "BIEGLER.md": "056a0976f22ba02f8df380547032fd53ae7fc95c7b0a65246ec390515cb6c723",
    "STRESS.md": "0ab4571bffc66d7fc951258ff82effaf314097533e99d5204266bcd87abdf5f9",
}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float):
        if not np.isfinite(x):
            raise ValueError("Nonfinite output")
        return float(f"{x:.7g}")
    return x


def build(root):
    if any(sha256((HERE / k).read_bytes()).hexdigest() != v for k, v in PLANS.items()):
        raise ValueError("Decision records changed")
    surgery, slopes = changes.surgery(root)
    return clean(
        {
            "plans": PLANS,
            "surgery": surgery,
            "families": changes.families(root, slopes),
            "stress": biegler.analyze(root),
            "post_score": {
                "weight_loss": diagnostics.weight_loss(root),
                "affine": ceiling.analyze(root),
                "family_history": history.diagnostic(*alter.load(root), 73109),
                "families": diagnostics.family_sensitivity(root),
                "variance_floor": diagnostics.variance_floor(),
            },
        }
    )


def verify(folder, fetch=False, write=False):
    result = build(sources.verify(folder, fetch))
    path = HERE / "results.json"
    if write:
        path.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    if json.loads(path.read_text()) != result:
        raise ValueError("Aggregate score mismatch")
    print("Measurement screen", result["surgery"]["measurement_pass"])
    print("Model specificity", result["surgery"]["specific_pass"])
    print("Future forecast", result["families"]["screen_pass"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.fetch, args.write)
