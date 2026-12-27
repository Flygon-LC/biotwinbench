"""Check published calculations or reproduce both analyses from public summary tables."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import audit, evaluate, view
from .sources import HERE


def check():
    for doc, code, plan in [("PLAN", evaluate, "results"), ("CEILING", audit, "audit")]:
        if (
            sha256((HERE / (doc + ".md")).read_bytes()).hexdigest() != code.PLAN
            or json.loads((HERE / (plan + ".json")).read_text())["plan"] != code.PLAN
        ):
            raise ValueError("Plan mismatch")
    data = json.loads((HERE / "results.json").read_text())
    extra = json.loads((HERE / "audit.json").read_text())
    if data["passed"] or data["tests"]["main"]["pairs"] != 309:
        raise ValueError("Changed outcome")
    for name in ("baseline", "conditional"):
        for panel in data["tests"].values():
            for row in panel[name].values():
                _, ref, model, _ = row["mse"]
                if not math.isclose(
                    model, ref * (1 - row["reduction"][0] / 100), abs_tol=2e-9
                ):
                    raise ValueError("Error ratio mismatch")
        slope, square = extra[name]["curve"]
        gain = data["tests"]["main"][name]["all"]["reduction"][0]
        if not math.isclose(slope - square, gain, abs_tol=2e-9):
            raise ValueError("Mixture mismatch")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Outdated demo")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", nargs="?", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    check()
    print("Plans, ratios, blend and offline display match.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the repository")
        result = evaluate.run(args.cache, args.download)
        checks = audit.run(args.cache)
        for k, obj in (("results", result), ("audit", checks)):
            if evaluate.dump(obj) != (HERE / (k + ".json")).read_text():
                raise ValueError(k + " mismatch")
        print("Reproduced all comparisons and the independent regression checks.")
    elif args.download:
        p.error("Name an external cache directory")


if __name__ == "__main__":
    main()
