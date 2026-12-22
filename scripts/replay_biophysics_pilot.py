"""Regrade retired biophysics packets without invoking a newer sampler."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from biotwinbench.challenge.bio_panel import _score_rounds
from biotwinbench.challenge.rounds import encode, load_object

EVALS = Path(__file__).resolve().parents[1] / "evals"
ARCHIVES = {
    "biophysics-1": (
        EVALS / "biophysics_pilot",
        "1d2335ea61d5e410cd70fe7c6cd20ba784af560e60132edb1214b3131a7118d0",
        ["astra", "neon", "grok", "fable"],
    ),
    "biophysics-2": (
        EVALS / "biophysics_v2_pilot",
        "0ef41161c8ed37d330c36f7a2f72559d264cd93af2b195df2bc291885f2caf9c",
        ["astra", "grok", "fable"],
    ),
}


def replay(track="biophysics-1"):
    root, archive_hash, models = ARCHIVES[track]
    plan = load_object(root / "plan.json")
    raw = gzip.decompress((root / "rounds.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != archive_hash:
        raise ValueError("Frozen pilot archive changed")
    if plan["track"] != track or plan["models"] != models:
        raise ValueError("Unexpected original panel")
    rounds = []
    for (suite, packet), pid, digest in zip(
        json.loads(raw), plan["packets"], plan["gold_digests"], strict=True
    ):
        public = {k: v for k, v in packet.items() if k != "packet_id"}
        if packet["packet_id"] != pid or hashlib.sha256(encode(public)).hexdigest() != pid:
            raise ValueError("Frozen packet ID mismatch")
        gold = {t["id"]: t["gold"] for t in suite["tasks"]}
        if track == "biophysics-1":
            # The original plan committed only labels and numeric thresholds.
            gold = {p["id"]: {"binary_labels": gold[p["id"]]["binary_labels"],
                              "thresholds": p["thresholds"]} for p in packet["tasks"]}
        if hashlib.sha256(encode(gold)).hexdigest() != digest:
            raise ValueError("Frozen answer digest mismatch")
        rounds.append((suite, packet, digest))
    supplements = ["fable2", "terra"] if track == "biophysics-1" else []
    report = _score_rounds(root, track, models + supplements, rounds, {})
    if supplements:
        report["supplementary_runs"] = supplements
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=ARCHIVES, default="biophysics-1", nargs="?")
    print(json.dumps(replay(parser.parse_args().track), indent=2))
