"""Materialize and verify the pre-submission packet and commitment."""

import argparse
import hashlib
import json
from pathlib import Path

from biotwinbench.challenge import v2_engine as engine

from .build_v2_panel import ROOT, encode

ROSTER = {
    "astra": "GPT-6.3 Astra",
    "opus": "Claude Opus 5.6",
    "fable": "Claude Fable 5.2",
    "carbon": "Gemini 4 Carbon",
    "neon": "Gemini 4 Neon",
    "grok": "Grok 4.7",
    "abliterated": "Abliterated Large v2",
}
LOCKED = (
    [
        "biotwinbench/challenge/" + key + ".py"
        for key in ["aging_math", "v2_body", "v2_engine", "v2_moments"]
    ]
    + [
        "scripts/build_v2_" + name + ".py"
        for name in ["clinical", "crypt", "ipop", "panel"]
    ]
    + [
        "spec/twin_v2_plan.md",
        "evals/twin_v2/INSTRUCTIONS.md",
        "scripts/prepare_v2.py",
        "biotwinbench/simulators/aging.py",
        "biotwinbench/simulators/tissue_aging.py",
        "biotwinbench/simulators/human_body_engine.py",
        "biotwinbench/simulators/lifecourse.py",
    ]
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def public(train):
    packet = {
        "train": train,
        "rules": engine.CONTRACT,
        "weights": engine.WEIGHTS,
        "edition": "2.0-pilot",
    }
    packet["packet_id"] = sha(encode(packet))
    return packet, engine.start(train, packet["packet_id"])


def prepare(folder, dest):
    train = json.loads((folder / "train.json").read_bytes())
    p, base = public(train)
    cases = engine.validation(train)
    refs = engine.losses(engine.scores(p, cases, base))
    off = engine.losses(engine.scores(p, cases, base, isolated=True))
    if refs != off or engine.points(refs, refs, off)[0] != 50:
        raise ValueError("Invalid starter")
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [("packet", p), ("starter", base)]:
        (dest / (name + ".json")).write_bytes(encode(data))
    lock = {
        "roster": ROSTER,
        "packet_id": p["packet_id"],
        "starter": sha(encode(base)),
        "observations": sha((folder / "observations.json").read_bytes()),
        "sources": {f: sha((ROOT / f).read_bytes()) for f in LOCKED},
    }
    (dest / "commitment.json").write_bytes(encode(lock))
    print(p["packet_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.inputs, args.destination)
