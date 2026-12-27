"""Offline score replay, with optional re-extraction of original cancer data."""

import argparse
import json
import math
import os
from pathlib import Path


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Invalid calculation")
        return round(float(value), 7)
    return value


def evaluate(data):
    from biotwinbench.simulators.telomere_polarity import decide, panel, score

    if set(data) != {"initial", "fresh", "screen"}:
        raise ValueError("Missing panel")
    panels = {name: panel(x["data"]) for name, x in data.items()}
    seen = set()
    for x in data.values():
        for r in x["data"]:
            key = tuple(r[1:3])
            if key in seen:
                raise ValueError("Overlapping genomic positions")
            seen.add(key)
    results = {
        name: score(panels["initial"], None if name == "initial" else m)
        for name, m in panels.items()
    }
    results["criteria"] = decide(results)
    return clean(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.sources:
        parser.error("Set --sources to a cache directory")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    from studies.telomere.polarity import demo
    from studies.telomere.polarity import sources as s

    s.checked(s.ROOT / "PLAN.md", s.PLAN)
    read = lambda name: json.loads((s.ROOT / (name + ".json")).read_text())
    data = read("matched")
    from studies.telomere.polarity import taiwan

    if args.sources:
        if taiwan.extract(args.sources, args.download) != read("taiwan"):
            raise ValueError("Taiwan source changed")
        print("Verified Taiwanese data")
        raw = {
            key: s.extract(s.obtain(args.sources, key, args.download))
            for key in s.FILES
        }
        if raw != read("cancer"):
            raise ValueError("Cancer sources differ")
        from studies.telomere.polarity.orientation import verify

        for key in s.FILES:
            print(
                "Checked original orientation",
                key,
                verify(s.obtain(args.sources, key, False), raw[key]),
            )
        print("Verified cancer sources")
    if s.merge(read("cancer")) != data:
        raise ValueError("Panel mismatch")
    print("Verified aligned studies")
    results = evaluate(data)
    if results != read("results"):
        raise ValueError("Score mismatch")
    from studies.telomere.polarity import audit

    if audit.run(data, results) != read("audit"):
        raise ValueError("Audit mismatch")
    print("Verified forecasts, paired ranges, second solver and decisions")
    external = taiwan.run(data, read("taiwan"))
    if external != read("external"):
        raise ValueError("Taiwan scores changed")
    from studies.telomere.polarity import diagnostic

    if diagnostic.run(data) != read("diagnostic") or diagnostic.recalibrate(
        data, read("taiwan")
    ) != read("calibration"):
        raise ValueError("Post hoc checks differ")
    print("Verified external test and exploratory recalibration")
    if demo.render(results, external) != (s.ROOT / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    print("Verified demo")


if __name__ == "__main__":
    main()
