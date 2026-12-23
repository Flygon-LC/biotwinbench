"""Verify and replay the BioTwinBench 2.0 retrospective pilot."""

import hashlib
import html
import json
import math
from datetime import date
from pathlib import Path

from . import v2_engine as engine

LOCK = "a31321c464a9d7723663f468d46a6ccfff6502701ef84ba8baa3ab1614ae3fa2"
MANIFEST = "1664958b43256877a9d8b9df350f8a8ce292134279f9e7ec8f3336108a6aaad1"
BODY = "817e72dbe79b50116c35695285799470c508c9d4ad300127195d5292d0fd30f0"
MAX_BYTES = 49152


def serialized(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected=None, limit=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    if limit is not None and path.stat().st_size > limit:
        raise ValueError(f"File too large at {path}")
    raw = path.read_bytes()
    if expected is not None and digest(raw) != expected:
        raise ValueError(f"Invalid digest at {path}")
    try:
        return engine.strict(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON at {path}") from exc


def draw_seed(files):
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def commitment(root):
    lock = read(root / "commitment.json", LOCK)
    for name, expected in lock["sources"].items():
        source = Path(__file__).parents[2] / name
        # The wheel includes the simulation and scoring modules. Scripts live in the source checkout.
        if (
            name.startswith("biotwinbench/")
            or (Path(__file__).parents[2] / "scripts/prepare_v2.py").is_file()
        ) and digest(source.read_bytes().replace(b"\r\n", b"\n")) != expected:
            raise ValueError(f"Changed locked file {name}")
    packet = read(root / "packet.json")
    body = {k: v for k, v in packet.items() if k != "packet_id"}
    if (
        packet.get("packet_id") != lock["packet_id"]
        or digest(serialized(body)) != lock["packet_id"]
    ):
        raise ValueError("Development packet changed")
    starter = read(root / "starter.json", lock["starter"])
    if starter != engine.start(packet["train"], lock["packet_id"]):
        raise ValueError("Reference changed")
    return lock, packet, starter


def inventory(root, lock, *, expected=None):
    manifest = read(root / "manifest.json", expected)
    if set(manifest) != {"date", "files", "notes"} or any(
        type(manifest[k]) is not dict or manifest[k].keys() != lock["roster"].keys()
        for k in ("files", "notes")
    ):
        raise ValueError("Manifest and roster disagree")
    if (
        type(manifest["date"]) is not str
        or date.fromisoformat(manifest["date"]).isoformat() != manifest["date"]
    ):
        raise ValueError("Invalid trial date")
    folder = root / "submissions"
    files = manifest["files"]
    expected = {s + ".json" for s, h in files.items() if h is not None}
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != expected:
        raise ValueError("Unexpected submission inventory")
    for slug, note in manifest["notes"].items():
        if (
            type(note) is not str
            or not note.strip()
            or len(note.encode("utf-16-le")) > 3000
        ):
            raise ValueError(f"Invalid note for {slug}")
        if files[slug] is not None:
            read(folder / (slug + ".json"), files[slug], MAX_BYTES)
    return manifest


def loss_stats(rows):
    losses = engine.losses(rows)
    # Same hierarchy and weights as the official loss, replacing log score by squared error.
    mse = engine.losses([(*row[:-1], row[3]) for row in rows])
    return {
        k: {"loss": round(v, 9), "rms": round(math.sqrt(mse[k]), 9)}
        for k, v in losses.items()
    }


def estimate(packet, obs, model, ref, method=None):
    raw = engine.scores(packet, obs, model, method=method)
    loss = engine.losses(raw)
    if method:
        off = None
    else:
        disconnected = engine.scores(packet, obs, model, isolated=True)
        off = engine.losses(disconnected)
    if loss.keys() != engine.WEIGHTS.keys():
        raise ValueError("Incomplete evaluation")
    score, parts = engine.points(loss, ref, off)
    out = {"score": score, "parts": parts}
    details = {"full": loss_stats(raw)}
    # TeloBench mixes measurements in different units. Report the component's
    # three separate sources and the actual molecular forecasts for inspection.
    telomere = engine.losses(
        [
            (group, group, key, e, s, val)
            for domain, group, key, e, s, val in raw
            if domain == "telomere"
        ]
    )
    details["telomere_loss"] = {k: round(v, 9) for k, v in telomere.items()}
    details["crypt_forecasts"] = [
        {
            k: round(v, 6)
            for k, v in engine.crypt_path(model["crypt"], source, target["age"]).items()
        }
        for source, target in zip(packet["train"]["crypt"], obs["crypt"], strict=True)
    ]
    if off is not None:
        out["uncoupled"], details["uncoupled_parts"] = engine.points(off, ref)
        details["uncoupled"] = loss_stats(disconnected)
        details["unpenalized"] = engine.points(loss, ref)[0]
        # Unranked sensitivity check. Keep each forecast center, replacing only
        # the uncertainty with the same fixed scales used by the controls.
        fixed = model | {
            "sigma": engine.start(packet["train"], packet["packet_id"])["sigma"]
        }
        fixed_score, fixed_parts = engine.points(
            engine.losses(engine.scores(packet, obs, fixed)),
            ref,
            engine.losses(engine.scores(packet, obs, fixed, isolated=True)),
        )
        details["reference_sd"] = {"score": fixed_score, "parts": fixed_parts}
    # Keep errors per clinical endpoint and horizon in SD units.
    details["clinical_rmse"] = {}
    for domain, key, j, mse, _, _ in raw:
        if key in packet["train"]["cohorts"]:
            label = (
                key
                + "/"
                + domain
                + "/"
                + packet["train"]["cohorts"][key]["names"][int(j)]
            )
            details["clinical_rmse"].setdefault(label, []).append(
                round(math.sqrt(mse), 8)
            )
    return out, details


def rank(rows):
    rows.sort(
        key=lambda r: (r["score"] is None, -(r["score"] or 0), r["name"].casefold())
    )
    for i, row in enumerate(rows):
        row["rank"] = None
        if row["score"] is not None:
            row["rank"] = (
                rows[i - 1]["rank"]
                if i and rows[i - 1]["score"] == row["score"]
                else i + 1
            )


def omit(rows):
    out = {}
    for skipped, w in engine.WEIGHTS.items():
        subset = [
            {
                "name": r["name"],
                "slug": r["slug"],
                "score": round(
                    math.fsum(
                        v * engine.WEIGHTS[k]
                        for k, v in r["parts"].items()
                        if k != skipped
                    )
                    / (100 - w),
                    6,
                ),
            }
            for r in rows
            if r["parts"] is not None
        ]
        rank(subset)
        out[skipped] = subset
    return out


def replay(root, submission=None):
    lock, packet, base = commitment(root)
    manifest = inventory(root, lock, expected=MANIFEST)
    obs = read(root / "observations.json", lock["observations"])
    draw = read(root / "body.json", BODY)
    if draw["seed"] != draw_seed(manifest["files"]) or len(draw["cases"]) != 20:
        raise ValueError("Wrong synthetic draw")
    obs["body"] = draw["cases"]
    ref = engine.losses(engine.scores(packet, obs, base))
    if submission is not None:
        program = read(submission, limit=MAX_BYTES)
        return estimate(packet, obs, program, ref)
    models = []
    diagnostics = {"body_sha256": digest(serialized(draw)), "entries": {}}
    for slug, name in lock["roster"].items():
        row = {
            "slug": slug,
            "name": name,
            "note": manifest["notes"][slug],
            "parts": None,
            "score": None,
            "uncoupled": None,
        }
        if manifest["files"][slug] is not None:
            program = read(
                root / "submissions" / (slug + ".json"),
                manifest["files"][slug],
                MAX_BYTES,
            )
            try:
                result, diag = estimate(packet, obs, program, ref)
            except (ValueError, ArithmeticError, RecursionError) as exc:
                row["note"] += " Rejected by the driver."
                diagnostics["entries"][slug] = {"invalid": str(exc)}
            else:
                row.update(result)
                diagnostics["entries"][slug] = diag
        models.append(row)
    rank(models)
    diagnostics["omit_component"] = omit(models)
    controls = []
    for slug, name in engine.MODES.items():
        result, diag = estimate(
            packet, obs, base, ref, "persistence" if slug == "reference" else slug
        )
        controls.append({"slug": slug, "name": name, **result})
        diagnostics["entries"][slug] = diag
    if controls[0]["score"] != 50 or any(
        v != 50 for v in controls[0]["parts"].values()
    ):
        raise ValueError("Reference mismatch")
    return {
        "date": manifest["date"],
        "packet_id": lock["packet_id"],
        "edition": packet["edition"],
        "weights": engine.WEIGHTS,
        "rows": models,
        "controls": controls,
    }, diagnostics


def markdown(board):
    lines = [
        "# BioTwinBench 2.0 pilot",
        "",
        board["date"]
        + " · [Interactive scores](https://labs.flygonlc.com/aging/bench) · [Protocol](../../spec/twin_v2_plan.md) · [Findings](../../spec/twin_v2.md) · [Raw scores](results.json) · [Diagnostics](diagnostics.json)",
        "",
        "Higher scores are better. The fixed forecast scores 50 in each component. Scores measure relative forecast quality including uncertainty. They are not percentages of human aging simulated. Only the ten-system component uses synthetic data.",
        "",
        "Overall includes an extra penalty on the coupling and body tests. If links make a forecast worse, the score counts the excess loss twice. The disabled run has no such penalty. See the unpenalized totals in the [diagnostics](diagnostics.json).",
        "",
        "| Rank | Model | Overall / 100 | TeloBench | PolFidelityBench | Links disabled |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in board["rows"]:
        if row["rank"] is None:
            lines.append(f"| — | {row['name']} | Unscored | — | — | — |")
        else:
            lines.append(
                f"| {row['rank']} | [{row['name']}](submissions/{row['slug']}.json) | {row['score']:.2f} | {row['parts']['telomere']:.2f} | {row['parts']['polymerase']:.2f} | {row['uncoupled']:.2f} |"
            )
    valid = [r for r in board["rows"] if r["rank"] is not None] + board["controls"]
    lines += [
        "",
        "## Component scores",
        "",
        "| Component | Weight | " + " | ".join(r["name"] for r in valid) + " |",
        "|---|---:|" + "---:|" * len(valid),
    ]
    for k, w in [*board["weights"].items(), ("overall", 100)]:
        data = [r["score"] if k == "overall" else r["parts"][k] for r in valid]
        lines.append(f"| {k} | {w} | " + " | ".join(f"{x:.2f}" for x in data) + " |")
    lines += [
        "",
        "All controls keep the starter’s uncertainty estimates. The last three change only the clinical forecasts. Disabling links removes clinical cross-channel terms and replaces remote body inputs with local signals. The other panels stay fixed.",
        "",
        "## Run notes",
        "",
        "All source studies were public. Separate working folders relied on instructions for isolation. An Astra session administered the round and a separate Astra session entered it. The size and timing of the forecasts differ across studies. Individual clinical records are excluded from the archive.",
        "",
    ]
    for r in board["rows"]:
        note = html.escape(" ".join(r["note"].split()), quote=False)
        lines.append(f"- **{r['name']}** — {note}")
    return "\n".join(lines) + "\n"


def configure(parser):
    parser.add_argument("--archive", type=Path, default=Path("evals/twin_v2"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--check", action="store_true", help="Recompute and compare all three reports"
    )
    actions.add_argument(
        "--write-reports", action="store_true", help="Write verified reports"
    )
    actions.add_argument(
        "--submission",
        type=Path,
        help="Evaluate a local forecast file on the released panel",
    )
    parser.set_defaults(func=command)


def command(args):
    try:
        report, diag = replay(args.archive, args.submission)
    except (KeyError, IndexError, TypeError, RecursionError, ArithmeticError) as exc:
        raise ValueError(f"Invalid 2.0 archive or program ({exc})") from exc
    if args.submission:
        print(serialized({"result": report, "diagnostics": diag}).decode(), end="")
        return 0
    for name, raw in [
        ("results.json", serialized(report)),
        ("diagnostics.json", serialized(diag)),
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
