"""Replay the BioTwinBench 3.0 transfer round and score local, unranked programs."""

import math
import sys
from pathlib import Path
from statistics import fmean

from . import transfer_engine as engine
from .linked import rank
from .twin_v2 import digest, inventory, read, serialized

LOCK = "ee53285be7f3cac211676efacb9acd7bc6cd6ea45b1dc22cb628d96ae2413f66"
MANIFEST = "0bd3b6ae983da31c38c7976b57e0964f6b3329e6a8133f42e4cfb296f76ad131"
PAIRED = "35beb746ff41a7820cbb538da915f866ab9766d82629fbe8b09174a7c53f2fe3"
LIMIT = 16384
LABELS = [
    "Trajectory",
    "Mobility",
    "Systems",
    "Vitals",
    "TeloBench",
    "PolFidelityBench",
]


def default_root():
    path = Path(__file__).resolve().parents[2] / "evals/transfer_v3"
    if path.is_dir():
        return path
    return Path(sys.prefix) / "share/biotwinbench/evals/transfer_v3"


def verify(root):
    lock = read(root / "commitment.json", LOCK)
    base = Path(__file__).resolve().parents[2]
    for name, sha in lock["sources"].items():
        path = base / name
        if name.startswith("evals/transfer_v3/"):
            path = root / Path(name).name
        elif (
            not name.startswith("biotwinbench/")
            and not (base / "pyproject.toml").is_file()
        ):
            continue
        if digest(path.read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Changed protocol file {name}")
    packet = read(root / "packet.json")
    if (
        packet["packet_id"] != lock["packet_id"]
        or digest(serialized({k: v for k, v in packet.items() if k != "packet_id"}))
        != lock["packet_id"]
    ):
        raise ValueError("Changed development packet")
    starter = read(root / "starter.json", lock["starter"])
    if starter != engine.starter(packet):
        raise ValueError("Changed reference program")
    manifest = inventory(root, lock, expected=MANIFEST)
    target = read(root / "moments.json", lock["held"])
    return packet, starter, lock, manifest, target


def weighted(parts):
    # Python 3.11 and 3.12+ sum floats differently at half-point ties.
    # Match the collection runtime with compensated sums on all supported versions.
    total = math.fsum(engine.WEIGHTS[k] * value for k, value in parts.items())
    return round(total / sum(engine.WEIGHTS[k] for k in parts), 6)


def longitudinal(parts):
    return weighted({k: parts[k] for k in engine.PANELS})


def diagnose(loss, baseline, target):
    """Separate forecasting, masked estimation and original scale error."""
    by_mode = {"unmasked": {}, "masked": {}}
    rmse = {}
    for k in engine.PANELS:
        n = len(loss[k]) // 2
        sd = target[k]["scale"]
        scores = [
            engine.points(b, l) for b, l in zip(baseline[k], loss[k], strict=True)
        ]
        by_mode["unmasked"][k] = round(fmean(scores[:n]), 6)
        by_mode["masked"][k] = round(fmean(scores[n:]), 6)
        rmse[k] = [
            round(math.sqrt(v) * sd[i % len(sd)], 8) for i, v in enumerate(loss[k][:n])
        ]
    for k in ("telomere", "polymerase"):
        rmse[k] = round(math.sqrt(loss[k][0]), 8)
    return {
        mode: {"score": longitudinal(parts), "parts": parts}
        for mode, parts in by_mode.items()
    } | {"rmse": rmse}


def assess(packet, target, answer, control=None):
    moments = {k: v["moment"] for k, v in target.items()}
    baseline = engine.errors(
        engine.predictions(packet, engine.starter(packet)), moments
    )
    report, loss = engine.evaluate(packet, moments, answer, control)
    report["score"] = weighted(report["parts"])
    details = diagnose(loss, baseline, target)
    if not control:
        off, off_loss = engine.evaluate(packet, moments, answer, isolated=True)
        off["score"] = weighted(off["parts"])
        report["unlinked"] = off["score"]
        details["unlinked"] = diagnose(off_loss, baseline, target) | off
    details["longitudinal"] = longitudinal(report["parts"])
    return report, details


def replay(root, submission=None):
    packet, starter, lock, manifest, target = verify(root)
    if submission:
        return assess(packet, target, read(submission, limit=LIMIT))
    controls, rows, details = [], [], {}
    for slug, name in engine.CONTROLS.items():
        result, details[slug] = assess(packet, target, starter, slug)
        controls.append({"slug": slug, "name": name, **result})
    for slug, name in lock["roster"].items():
        row = {
            "slug": slug,
            "name": name,
            "note": manifest["notes"][slug],
            "rank": None,
            "score": None,
            "parts": None,
            "unlinked": None,
        }
        sha = manifest["files"][slug]
        if sha:
            try:
                answer = read(root / "submissions" / (slug + ".json"), sha, LIMIT)
                result, details[slug] = assess(packet, target, answer)
                row.update(result)
            except (ValueError, ArithmeticError):
                row["note"] = "The archived program failed validation."
        rows.append(row)
    rank(rows)
    counts = {
        k: {a: p[a] for a in ("train", "test")} for k, p in packet["panels"].items()
    }
    for key in ("telomere", "polymerase"):
        counts[key] = {
            "train": packet["crypt"]["donors"],
            "test": packet["crypt"]["test_donors"],
        }
    return {
        "edition": "3.0",
        "packet_id": packet["packet_id"],
        "date": manifest["date"],
        "counts": counts,
        "controls": controls,
        "rows": rows,
    }, details


def markdown(board, details):
    lines = [
        "# BioTwinBench 3.0 · Transfer",
        "",
        "Each column is out of 100. Repeating the last measurement and predicting zero molecular contrasts earns 50. Overall uses six new measurements and forecasts. No previous score carries over.",
        "",
        "| Rank | Model | Overall | " + " | ".join(LABELS) + " |",
        "|---:|---|" + "---:|" * 7,
    ]
    for row in board["rows"] + board["controls"]:
        if row["parts"] is not None:
            values = [row["score"]] + [row["parts"][k] for k in engine.WEIGHTS]
            lines.append(
                f"| {row.get('rank', 'Control')} | {row['name']} | "
                + " | ".join(f"{v:.3f}" for v in values)
                + " |"
            )
    lines += [
        "",
        "## Connections between measurements",
        "",
        "These four-panel scores omit the molecular tests. Forecasts use all histories. The masked run hides the history of each target in turn. The last column removes links between channels and scores forecasts with all histories available.",
        "",
        "| Model | Longitudinal | Forecasts | Masked | Forecasts without links |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in board["rows"] + board["controls"]:
        if row["parts"] is None:
            continue
        d = details[row["slug"]]
        off = f"{d['unlinked']['unmasked']['score']:.3f}" if "unlinked" in d else "—"
        lines.append(
            f"| {row['name']} | {d['longitudinal']:.3f} | {d['unmasked']['score']:.3f} | {d['masked']['score']:.3f} | {off} |"
        )
    lines += [
        "",
        "[Findings and limits](../../spec/transfer_results.md) · [Protocol](../../spec/transfer_plan.md) · [Full errors](diagnostics.json) · [Paired comparisons](paired.json)",
        "",
        "## Run notes",
        "",
    ]
    for row in board["rows"]:
        status = "" if row["rank"] else "Unscored. "
        lines.append(f"- **{row['name']}** — {status}{row['note']}")
    return "\n".join(lines) + "\n"


def configure(parser):
    parser.add_argument("--archive", type=Path, default=default_root())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--init", type=Path, help="Copy development materials to a new folder"
    )
    mode.add_argument("--submission", type=Path, help="Score an unranked JSON program")
    mode.add_argument(
        "--check", action="store_true", help="Check the archive against a fresh replay"
    )
    mode.add_argument("--write-reports", action="store_true")
    parser.set_defaults(func=command)


def command(args):
    root = args.archive
    if args.init:
        verify(root)
        args.init.mkdir(parents=True, exist_ok=False)
        for name in ("packet.json", "starter.json", "INSTRUCTIONS.md"):
            (args.init / name).write_bytes((root / name).read_bytes())
        (args.init / "answer.json").write_bytes((root / "starter.json").read_bytes())
        (args.init / "transfer_engine.py").write_bytes(
            Path(engine.__file__).read_bytes()
        )
        print(
            "Ready. Edit answer.json and run python3 -B transfer_engine.py in",
            args.init,
        )
        return 0
    report, details = replay(root, args.submission)
    if args.submission:
        print(serialized({"unranked": report, "diagnostics": details}).decode(), end="")
        return 0
    if args.check:
        read(root / "paired.json", PAIRED)
    for name, raw in [
        ("results.json", serialized(report)),
        ("diagnostics.json", serialized(details)),
        ("LEADERBOARD.md", markdown(report, details).encode()),
    ]:
        path = root / name
        if path.is_symlink() or (args.check and path.read_bytes() != raw):
            raise ValueError(f"Archive mismatch at {name}")
        if args.write_reports:
            path.write_bytes(raw)
    print(serialized(report).decode(), end="")
    return 0
