"""Regrade frozen forecasts and measure design-aware fits on identical worlds.

Run from the checkout with python -m evals.frontier_v1.verify.
The archived candidate programs are never imported or executed.
"""

from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from biotwinbench.discovery import frontier as f


def verify(root):
    records = defaultdict(list)
    packets = []
    seen = set()
    for name in ("frozen", "frozen2", "frozen3", "frozen4", "frozen5"):
        path = root / name
        result = f.replay(path)
        if result["mode"] != "blind" or set(result["models"]) != {"sol", "opus"}:
            raise ValueError("Unexpected design")
        with gzip.open(path / "retired.json.gz", "rb") as stream:
            archive = json.load(stream)
        panel = {"packet_id": result["packet_id"], "passes": {}}
        for model, entry in result["models"].items():
            if entry["valid"] != len(f.WORLD_IDS):
                raise ValueError("Incomplete responses")
            records[model].extend(entry["worlds"].items())
            panel["passes"][model] = entry["passed"]
        passed = 0
        for wid, world in archive["public"]["worlds"].items():
            fingerprint = f.digest(world)
            if fingerprint in seen:
                raise ValueError("Duplicate world")
            seen.add(fingerprint)
            pred = f._engine(wid.split("-")[0]).reference(world)
            score = f._world_score(archive["key"]["targets"][wid], result["control_rmse"][wid], pred)
            passed += score["passed"]
            records["family_aware"].append((wid, score))
        panel["passes"]["family_aware"] = passed
        packets.append(panel)

    def stats(rows):
        skill = [s["worst_skill"] for _, s in rows]
        return dict(
            n=len(rows),
            passed=sum(s["passed"] for _, s in rows),
            positive_both=sum(s > 0 for s in skill),
            at_least_ten_percent_both=sum(s >= 0.1 for s in skill),
            median_worst_skill=round(median(skill), 6),
        )

    models = {
        k: dict(
            **stats(v),
            by_family={
                family: stats([(w, s) for w, s in v if w.startswith(family + "-")]) for family in f.FAMILIES
            },
        )
        for k, v in records.items()
    }
    return dict(protocol=f.PROTOCOL, margin=f.MARGIN, packets=packets, models=models)


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2, sort_keys=True, allow_nan=False))
