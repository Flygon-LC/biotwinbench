"""Measure sensitivity to partitioning by refitting on 20 alternate splits."""

import argparse
from pathlib import Path

from biotwinbench.challenge import linked
from scripts import build_linked_panel as builder


def repeat(packet, data, initial_seed, answers, repeats=20):
    rows = []
    leads = dict.fromkeys(answers, 0)
    for i in range(1, repeats + 1):
        seed = linked.digest(f"{initial_seed}|repeat|{i}".encode())
        moments = {
            name: builder.aggregate(data[name], name, seed, panel)
            for name, panel in packet["panels"].items()
        }
        scores = {}
        for slug, answer in answers.items():
            try:
                result, _ = linked.evaluate(packet, moments, answer)
                scores[slug] = {
                    "followup": result["followup"],
                    "clinical": result["clinical"],
                }
            except (ValueError, ArithmeticError):
                scores[slug] = None
        if all(scores.values()):
            best = max(r["followup"] for r in scores.values())
            for slug, r in scores.items():
                leads[slug] += int(r["followup"] == best)
        rows.append({"repeat": i, "scores": scores})
    return {"seed": initial_seed, "followup_leads": leads, "repeats": rows}


def build(folder, root):
    packet, _, _, manifest, archive = linked.verify(root)
    data = builder.sources.load(folder) | builder.walk.load(folder)
    answers = {
        slug: linked.read(root / "submissions" / f"{slug}.json", sha, 8192)
        for slug, sha in manifest["files"].items()
        if sha
    }
    return repeat(packet, data, archive["seed"], answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("evals/linked_v21"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = linked.serialized(build(args.folder, args.archive))
    target = args.archive / "stability.json"
    if args.check:
        if target.read_bytes() != raw:
            raise SystemExit("Split sensitivity mismatch")
        print("Split sensitivity matches")
    else:
        target.write_bytes(raw)
