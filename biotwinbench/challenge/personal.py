"""Replay the cumulative BioTwinBench board or test an individual-change program."""

from pathlib import Path

from . import personal_engine as engine
from . import transfer, transfer_engine
from .linked import rank
from .twin_v2 import digest, inventory, read, serialized

LOCK = "d4b878089b2b16a6c7eb9d009347f4b64b1346ed395e43b2136753e1cbc95420"
MANIFEST = "571b2a7043164441a1429bbb9a052347fee1470760c2021bfa08d75d64d641f5"
PAIRED = "cc092a80b98a2946b5658513e42e1785a06dd2893e13ae80a82bbe4c1564fbe6"


def default_root():
    return transfer.default_root().parent / "personal"


def verify(root):
    lock = read(root / "commitment.json", LOCK)
    base = Path(__file__).resolve().parents[2]
    for name, sha in lock["sources"].items():
        path = base / name
        if name.startswith("evals/personal/"):
            path = root / path.name
        elif (
            not name.startswith("biotwinbench/")
            and not (base / "pyproject.toml").is_file()
        ):
            continue
        if digest(path.read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Changed protocol source {name}")
    packet = read(root / "packet.json")
    contents = {k: v for k, v in packet.items() if k != "packet_id"}
    if (
        packet["packet_id"] != lock["packet_id"]
        or digest(serialized(contents)) != packet["packet_id"]
    ):
        raise ValueError("Changed packet")
    if read(root / "starter.json") != engine.starter(packet):
        raise ValueError("Changed starter")
    manifest = inventory(root, lock, expected=MANIFEST)
    target = read(root / "moments.json", lock["held"])
    old = read(transfer.default_root() / "results.json", lock["transfer"])
    return packet, manifest, target, old


def programs(root, packet, manifest):
    entries = {}
    for slug, sha in manifest["files"].items():
        if sha:
            answer = read(root / "submissions" / (slug + ".json"), sha, engine.LIMIT)
            engine.validate(packet, answer)
            entries[slug] = (answer, "full")
    fixed = engine.starter(packet)
    for panel in fixed["models"].values():
        for rule in panel:
            rule["penalty"] = [0.1] * len(rule["penalty"])
    return entries | {
        "reference": (fixed, "reference"),
        "local": (fixed, "local"),
        "ridge": (fixed, "full"),
    }


def combined(transfer_score, personal):
    if transfer_score is None or personal is None:
        return None
    return round((2 * transfer_score + personal) / 3, 6)


def assess(packet, target, answer):
    return {
        mode: engine.evaluate(packet, answer, target, mode)
        for mode in ("full", "local", "restricted")
    }


def replay(root):
    packet, manifest, target, old = verify(root)
    paired = read(root / "paired.json", PAIRED)["paired"]
    prior = {row["slug"]: row for row in old["rows"] + old["controls"]}
    details = {}
    rows = []
    controls = []
    for slug, (answer, mode) in programs(root, packet, manifest).items():
        base = prior[slug]
        if mode == "full" and slug in manifest["files"]:
            report = assess(packet, target, answer)
            details[slug] = report
            result = report["full"]
        else:
            result = engine.evaluate(packet, answer, target, mode)
            details[slug] = {"full": result}
        row = {
            "slug": slug,
            "name": base["name"],
            "transfer": base["score"],
            "personal": result["score"],
            "parts": result["parts"],
            "score": combined(base["score"], result["score"]),
        }
        if slug in manifest["files"]:
            rows.append(
                row
                | {
                    "note": manifest["notes"][slug],
                    "local": details[slug]["local"]["score"],
                    "restricted": details[slug]["restricted"]["score"],
                    "rank": None,
                }
            )
        else:
            controls.append(row)
    if set(paired) != {row["slug"] for row in rows}:
        raise ValueError("Paired comparison roster mismatch")
    joint = details["ridge"]["full"]["score"]
    for row in rows:
        for k in ("local", "restricted", "ridge"):
            comparison = paired[row["slug"]][k]
            expected = row["personal"] - (joint if k == "ridge" else row[k])
            if (
                abs(comparison["delta"] - expected) > 1e-6
                or comparison["lower"] > comparison["upper"]
            ):
                raise ValueError("Invalid paired personal comparison")
    for slug, sha in manifest["files"].items():
        if sha is None:
            base = prior[slug]
            rows.append(
                {
                    "slug": slug,
                    "name": base["name"],
                    "transfer": base["score"],
                    "personal": None,
                    "score": None,
                    "parts": None,
                    "local": None,
                    "restricted": None,
                    "note": manifest["notes"][slug],
                    "rank": None,
                }
            )
    rank(rows)
    old_packet = read(transfer.default_root() / "packet.json")
    one = transfer_engine.starter(old_packet)
    one["polymerase"] = [1.0, 0.0]
    old_target = read(
        transfer.default_root() / "moments.json",
        read(transfer.default_root() / "commitment.json", transfer.LOCK)["held"],
    )
    details["equal_log_contrasts"] = transfer.assess(old_packet, old_target, one)[0][
        "parts"
    ]["polymerase"]
    return {
        "packet_id": packet["packet_id"],
        "date": manifest["date"],
        "rows": rows,
        "controls": controls,
        "paired": paired,
    }, details


def markdown(board):
    lines = [
        "# BioTwinBench · Overall scores",
        "",
        "Each model keeps its [six Transfer scores](../transfer_v3/LEADERBOARD.md). Transfer supplies two thirds of Overall and Individual change supplies one third. All scores are out of 100. A score of 50 matches the reference.",
        "",
        "| Rank | Model | Overall | Transfer | Individual change | Physical | Lung | Trial |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in board["rows"] + board["controls"]:

        def display(value):
            return "—" if value is None else f"{value:.3f}"

        values = [r["score"], r["transfer"], r["personal"]] + [
            (r["parts"] or {}).get(k) for k in engine.WEIGHTS
        ]
        lines.append(
            f"| {r.get('rank', 'Control') or '—'} | {r['name']} | "
            + " | ".join(map(display, values))
            + " |"
        )
    lines += [
        "",
        "## What did the extra inputs add?",
        "",
        "Personal points above each refit and above fixed joint ridge. Brackets show the middle 95% of 2,000 paired resamples.",
        "",
        "| Model | Own history and demographics | Without markers or simulator | Joint ridge |",
        "|---|---:|---:|---:|",
    ]
    for r in board["rows"]:
        if r["personal"] is None:
            continue
        values = [
            board["paired"][r["slug"]][k] for k in ("local", "restricted", "ridge")
        ]
        lines.append(
            f"| {r['name']} | "
            + " | ".join(
                f"{v['delta']:+.3f} [{v['lower']:+.3f}, {v['upper']:+.3f}]"
                for v in values
            )
            + " |"
        )
    lines += [
        "",
        "[Interpretation](../../spec/personal_results.md) · [Protocol](../../spec/personal_plan.md) · [Errors](diagnostics.json) · [Resampling and external checks](paired.json)",
        "",
        "## Run notes",
        "",
    ]
    lines.extend(f"- **{r['name']}** — {r['note']}" for r in board["rows"])
    return "\n".join(lines) + "\n"


def configure(parser):
    parser.add_argument("--archive", type=Path, default=default_root())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init", type=Path, help="Prepare a new development folder")
    mode.add_argument(
        "--submission", type=Path, help="Evaluate an unranked Individual change policy"
    )
    mode.add_argument(
        "--check", action="store_true", help="Verify the official archive"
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
        for module in (engine, transfer_engine):
            source = Path(module.__file__)
            (args.init / source.name).write_bytes(source.read_bytes())
        print("Edit answer.json and run python3 -B personal_engine.py in", args.init)
        return 0
    if args.submission:
        packet, _, target, _ = verify(root)
        result = assess(packet, target, read(args.submission, limit=engine.LIMIT))
        print(
            serialized(
                {
                    "unranked": result["full"],
                    "refits": {k: result[k]["score"] for k in ("restricted", "local")},
                }
            ).decode(),
            end="",
        )
        return 0
    board, details = replay(root)
    for name, raw in (
        ("results.json", serialized(board)),
        ("diagnostics.json", serialized(details)),
        ("LEADERBOARD.md", markdown(board).encode()),
    ):
        path = root / name
        if path.is_symlink() or (args.check and path.read_bytes() != raw):
            raise ValueError(f"Changed report {name}")
        if args.write_reports:
            path.write_bytes(raw)
    print(serialized(board).decode(), end="")
    return 0
