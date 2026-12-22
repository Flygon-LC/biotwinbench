"""Run or replay a panel of hidden systems and retrospective transfer tests.

Retirement is explicit. Only the synthetic worlds, case order, forecasts and
the schedule are archived. Reconstruct measurements from the verified release.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
from pathlib import Path
from statistics import median

from . import hidden, transfer
from .panel import _matches, validate_models
from .rounds import digest, encode, read, write

SYSTEMS = tuple(str(i) for i in range(1, 6))


def prepare(root, models):
    validate_models(models)
    if set(models) & {"custodian", "original", "schedule.json"}:
        raise ValueError("Reserved name")
    root.mkdir(mode=0o700, parents=True)
    tasks = {k: hidden.generate(root / "original" / k) for k in SYSTEMS}
    tasks["transfer"] = transfer.new(root / "original/transfer")
    schedule = dict(
        models=models,
        tasks=tasks,
        criteria=[
            "report the lower shifted skill and its median over all 5 systems",
            "beat both ridge and median on both panels with positive paired lower bounds",
        ],
        max_minutes_target=5,
    )
    write(root / "schedule.json", schedule)
    for model in models:
        out = root / model
        out.mkdir()
        shutil.copytree(root / "original", root / "custodian" / model)
        for task in tasks:
            source = "public/packet.json" if task == "transfer" else "public.json"
            shutil.copy(root / "original" / task / source, out / f"{task}.json")
    return schedule


def _score(schedule, root):
    results = {}
    for model in schedule["models"]:
        scores = {}
        for k in (*SYSTEMS, "transfer"):
            path = root / model / f"{k}-answer.json"
            folder = root / "custodian" / model / k
            if not path.is_file():
                scores[k] = {"status": "missing"}
                continue
            try:
                if k == "transfer":
                    report = transfer.grade(folder, read(path))
                else:
                    report = hidden.grade(folder, path)
            except (ValueError, ArithmeticError) as exc:
                scores[k] = {"status": "invalid", "reason": str(exc)}
                continue
            if report["packet_id"] != schedule["tasks"][k]["packet_id"] or report["mode"] != "blind":
                raise ValueError("Inconsistent diagnostic round")
            scores[k] = dict(status="ok", **report)
        skills = [scores[k]["worst_transfer_skill"] for k in SYSTEMS if scores[k]["status"] == "ok"]
        panels = scores["transfer"].get("panels", {})
        results[model] = dict(
            tasks=scores,
            median_worst_skill=median(skills) if len(skills) == len(SYSTEMS) else None,
            beats_both_controls_on_both_panels=bool(panels)
            and all(p["both_gain_intervals_positive"] for p in panels.values()),
        )
    return results


def _check(schedule):
    validate_models(schedule["models"])
    if set(schedule["tasks"]) != {*SYSTEMS, "transfer"}:
        raise ValueError("Incomplete diagnostic schedule")


def retire(root, dest):
    """Grade submitted answers once and declassify only an exhausted pilot."""
    schedule = read(root / "schedule.json")
    _check(schedule)
    original = root / "original"
    packet = read(original / "transfer/public/packet.json")
    order = {}
    for name, panel in packet.pop("panels").items():
        rows = {tuple(x): i for i, (x, _, _) in enumerate(transfer._load(name)[1])}
        order[name] = [rows[tuple(x)] for x in panel["test"].values()]
    cases = {k: {s: read(original / k / f"{s}.json") for s in ("public", "private")} for k in SYSTEMS}
    submissions = {}
    for model in schedule["models"]:
        submissions[model] = {
            k: read(path)
            for k in schedule["tasks"]
            if (path := root / model / f"{k}-answer.json").is_file()
        }
    archive = dict(schedule=schedule, systems=cases, order=order, envelope=packet, submissions=submissions)
    dest.mkdir(mode=0o700, parents=True)
    with (dest / "retired.json.gz").open("xb") as out:
        out.write(gzip.compress(encode(archive), mtime=0))
    summary = dict(schedule=schedule, results=_score(schedule, root))
    write(dest / "results.json", summary)
    return summary


class _Order:
    def __init__(self, indices):
        self.indices = indices

    def shuffle(self, rows):
        if sorted(self.indices) != list(range(len(rows))):
            raise ValueError("Invalid panel order")
        rows[:] = [rows[i] for i in self.indices]


def replay(dest):
    with gzip.open(dest / "retired.json.gz", "rb") as stream:
        data = stream.read((8 << 20) + 1)
        if len(data) > 8 << 20:
            raise ValueError("Oversize archive")
    archive = json.loads(data)
    schedule = archive["schedule"]
    _check(schedule)
    packet = dict(archive["envelope"], panels={})
    keys = {}
    for name in transfer.PANELS:
        packet["panels"][name], keys[name] = transfer._packet(name, _Order(archive["order"][name]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for model in schedule["models"]:
            (root / model).mkdir()
            base = root / "custodian" / model
            for k in SYSTEMS:
                (base / k).mkdir(parents=True)
                for section in ("public", "private"):
                    write(base / k / f"{section}.json", archive["systems"][k][section])
            folder = base / "transfer"
            (folder / "public").mkdir(parents=True)
            (folder / "private").mkdir()
            write(folder / "public/packet.json", packet)
            write(
                folder / "private/key.json",
                dict(packet_id=packet["packet_id"], labels=keys, checksum=digest(keys)),
            )
            for k in schedule["tasks"]:
                if k in archive["submissions"][model]:
                    write(root / model / f"{k}-answer.json", archive["submissions"][model][k])
        summary = dict(schedule=schedule, results=_score(schedule, root))
    if not _matches(summary, read(dest / "results.json")):
        raise ValueError("Retired diagnostic results changed")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "retire", "replay"):
        command = actions.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "prepare":
            command.add_argument("--models", nargs="+", required=True)
        elif name == "retire":
            command.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        report = prepare(args.root, args.models)
    elif args.action == "retire":
        report = retire(args.root, args.destination)
    else:
        report = replay(args.root)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
