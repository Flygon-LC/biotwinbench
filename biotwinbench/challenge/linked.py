"""Replay the linked human follow-up challenge and its series ranking."""

from pathlib import Path

from . import linked_engine as engine
from .twin_v2 import digest, draw_seed, inventory, read, serialized

LOCK = "2349498189540d6e3a57f64a9eb462833f9c1ca42c37acde8b051f40edefd44c"
MANIFEST = "3eb7cba9275b570cb9ebb456db7c138a1431ccdb7cd4a2b1b3294dfa818da786"
MOMENTS = "e1fd39b94e31d047bba77f21b33d28a06da61c189f1e4c97748ac38a83ea2ac5"
# Exact files from optional raw-data checks. The standard-library replay verifies
# integrity only. Recomputing these requires the locally downloaded workbooks.
SUPPLEMENTS = {
    "paired.json": "5fe7beceb8932bcfcf6c02fd024b5c9bb6088ee9e4a2adbc5e3cb161931c41da",
    "stability.json": "61f608b1b5d3b5436ca29951b3b24d2fd9aac336a0bc7a96fda1447d19332373",
}
CONTROLS = {
    "clinical": "Clinical ridge",
    "ridge": "All inputs",
    "mean": "Mean change",
    "persistence": "No change",
}


def verify(root):
    lock = read(root / "commitment.json", LOCK)
    base = Path(__file__).resolve().parents[2]
    for name, sha in lock["sources"].items():
        if (
            name.startswith("biotwinbench/")
            or (base / "scripts/build_linked_panel.py").exists()
        ) and digest((base / name).read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise ValueError(f"Locked input changed at {name}")
    packet = read(root / "packet.json")
    body = {k: v for k, v in packet.items() if k != "packet_id"}
    if (
        packet["packet_id"] != lock["packet_id"]
        or digest(serialized(body)) != lock["packet_id"]
        or (root / "packet.json").read_bytes() != serialized(packet)
        or digest((root / "INSTRUCTIONS.md").read_bytes())
        != packet["instructions_sha256"]
    ):
        raise ValueError("Packet changed")
    starter = read(root / "starter.json", lock["starter"])
    pilot = read(root / "pilot.json", lock["pilot"])
    manifest = inventory(root, lock, expected=MANIFEST)
    data = read(root / "moments.json", MOMENTS)
    if data["seed"] != draw_seed(manifest["files"]):
        raise ValueError("Wrong split seed")
    return packet, starter, pilot, manifest, data


def evaluate(packet, moments, answer):
    rules = engine.compile_policy(packet, answer)
    score, parts, full = engine.score(packet, moments, rules)
    reduced, without, clinical = engine.score(packet, moments, rules, False)
    return {
        "followup": score,
        "clinical": reduced,
        "parts": parts,
        "without": without,
    }, {"full": full, "clinical": clinical}


def rank(rows):
    rows.sort(
        key=lambda r: (-(r["score"] if r["score"] is not None else -1), r["name"])
    )
    for pos, r in enumerate(rows):
        if r["score"] is not None:
            r["rank"] = (
                rows[pos - 1]["rank"]
                if pos and rows[pos - 1]["score"] == r["score"]
                else pos + 1
            )


def replay(root, submission=None):
    packet, starter, pilot, manifest, data = verify(root)
    moments = data["moments"]
    if submission:
        return evaluate(packet, moments, read(submission, limit=8192))
    controls, rows, rmse = [], [], {}
    for slug, name in CONTROLS.items():
        rules = (
            engine.compile_policy(packet, starter)
            if slug in ("clinical", "ridge")
            else dict.fromkeys(moments, slug)
        )
        score, parts, values = engine.score(packet, moments, rules, slug != "clinical")
        controls.append({"slug": slug, "name": name, "followup": score, "parts": parts})
        rmse[slug] = {"full": values}
    for old in pilot["rows"]:
        slug = old["slug"]
        row = {
            "slug": slug,
            "name": old["name"],
            "note": manifest["notes"][slug],
            "score": None,
            "rank": None,
            "pilot": old["score"],
            "telomere": (old["parts"] or {}).get("telomere"),
            "polymerase": (old["parts"] or {}).get("polymerase"),
            "followup": None,
            "clinical": None,
            "parts": None,
            "without": None,
        }
        if manifest["files"][slug]:
            answer = read(
                root / "submissions" / (slug + ".json"), manifest["files"][slug], 8192
            )
            # An intact policy can still violate a bound on an unseen fold.
            # Keep file and digest failures outside this per-entry exception.
            try:
                result, rmse[slug] = evaluate(packet, moments, answer)
            except (ValueError, ArithmeticError):
                row["note"] = "Policy failed validation on the scoring folds."
            else:
                row.update(result)
                if row["pilot"] is not None:
                    row["score"] = round((row["pilot"] + row["followup"]) / 2, 6)
        rows.append(row)
    rank(rows)
    return {
        "edition": "2.1",
        "date": manifest["date"],
        "packet_id": packet["packet_id"],
        "seed": data["seed"],
        "counts": {k: v["count"] for k, v in packet["panels"].items()},
        "rows": rows,
        "controls": controls,
    }, rmse


def markdown(board):
    def num(v):
        return "—" if v is None else f"{v:.3f}"

    lines = [
        "# BioTwinBench 2.1",
        "",
        "Overall is the mean of the new follow-up test and the frozen 2.0 pilot. Both are required. The molecular columns come from that pilot. Higher scores are better. A score of 50 matches the reference. Points do not measure percent accuracy.",
        "",
        "| Rank | Model | Overall / 100 | Follow-up | Pilot | TeloBench | PolFidelityBench |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in board["rows"]:
        label = (
            f"[{r['name']}](submissions/{r['slug']}.json)" if r["parts"] else r["name"]
        )
        lines.append(
            f"| {r['rank'] or '—'} | {label} | "
            + " | ".join(
                num(r[k])
                for k in ("score", "followup", "pilot", "telomere", "polymerase")
            )
            + " |"
        )
    panels = ("mobility", "kidney", "graft", "cognition", "walk")
    lines += [
        "",
        "## Linked follow-up",
        "",
        "Each study contributes one fifth. The final column repeats each policy with only the clinical predictors. Controls are listed separately below the models. Differences near 50 can reflect sampling noise.",
        "",
        "| Model or control | Follow-up | Mobility | Kidney | Graft | Cognition | Walk and heart rate | Clinical only |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    entries = sorted(
        (r for r in board["rows"] if r["parts"]),
        key=lambda r: (-r["followup"], r["name"]),
    )
    for r in entries + board["controls"]:
        lines.append(
            f"| {r['name']} | {num(r['followup'])} | "
            + " | ".join(num(r["parts"][k]) for k in panels)
            + f" | {num(r.get('clinical'))} |"
        )
    lines += [
        "",
        "[Study results and limitations](../../spec/linked_results.md) · [Scoring protocol](../../spec/linked_plan.md) · [Errors in original units](rmse.json) · [Paired resampling](paired.json)",
        "",
        "## Run notes",
        "",
    ]
    for r in board["rows"]:
        lines.append(f"- **{r['name']}** — {r['note']}")
    return "\n".join(lines) + "\n"


def configure(parser):
    parser.add_argument("--archive", type=Path, default=Path("evals/linked_v21"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--check",
        action="store_true",
        help="Compare scores, errors and leaderboard with replay",
    )
    actions.add_argument("--write-reports", action="store_true")
    actions.add_argument(
        "--submission", type=Path, help="Evaluate a local policy on the released folds"
    )
    parser.set_defaults(func=command)


def command(args):
    if args.check:
        for name, sha in SUPPLEMENTS.items():
            read(args.archive / name, sha)
    report, diag = replay(args.archive, args.submission)
    if args.submission:
        print(serialized({"result": report, "rmse": diag}).decode(), end="")
        return 0
    for name, raw in [
        ("results.json", serialized(report)),
        ("rmse.json", serialized(diag)),
        ("LEADERBOARD.md", markdown(report).encode()),
    ]:
        path = args.archive / name
        if path.is_symlink():
            raise ValueError(f"Unexpected link at {name}")
        if args.check and path.read_bytes() != raw:
            raise ValueError(f"Archived {name} differs from replay")
        if args.write_reports:
            path.write_bytes(raw)
    print(serialized(report).decode(), end="")
    return 0
