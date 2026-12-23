"""Verify the score archive and replay the next-visit extension of BioTwinBench."""

from pathlib import Path

from ..simulators.physical_dynamics import forecast
from . import personal
from . import visit_engine as engine
from .linked import rank
from .twin_v2 import digest, inventory, read, serialized

LOCK = "27553960def47fac33f186488d6d40395f945039c98355721065abe32e114201"
MANIFEST = "52dd6f812cc714cec9b1dbe558ff9063c87ee137f58bf6e144b6bdcc80c4ae0b"
PAIRED = "b96c23703c2119b8a531592a57d9047bc7718219146f5fad169962840f307d51"


def default_root():
    return personal.default_root().parent / "visit"


def verify(root):
    lock = read(root / "commitment.json", LOCK)
    base = Path(__file__).resolve().parents[2]
    for name, sha in lock["sources"].items():
        path = base / name
        if name.startswith("evals/visit/"):
            path = root / path.name
        elif (
            not name.startswith("biotwinbench/")
            and not (base / "pyproject.toml").is_file()
        ):
            continue
        if (
            path.is_symlink()
            or digest(path.read_bytes().replace(b"\r\n", b"\n")) != sha
        ):
            raise ValueError(f"Changed protocol source {name}")
    packet = read(root / "packet.json")
    if (
        packet["packet_id"] != lock["packet_id"]
        or digest(serialized({k: v for k, v in packet.items() if k != "packet_id"}))
        != packet["packet_id"]
        or packet["methods"] != list(engine.METHODS)
        or read(root / "starter.json") != engine.single(packet, "calibrated")
    ):
        raise ValueError("Invalid development packet")
    old = read(personal.default_root() / "results.json", lock["previous"])
    target = read(root / "moments.json", lock["held"])
    manifest = inventory(root, lock, expected=MANIFEST)
    return packet, manifest, target, old


def replay(root):
    packet, manifest, held, old = verify(root)
    paired = read(root / "paired.json", PAIRED)["paired"]
    prior = {row["slug"]: row for row in old["rows"] + old["controls"]}
    details = {}

    def evaluate(slug, answer):
        details[slug] = {
            group: engine.evaluate(packet, answer, m) for group, m in held.items()
        }
        return details[slug]["additional"]

    def row(slug, result):
        base = prior[slug]
        value = result.get("visit")
        return {
            "slug": slug,
            "name": base["name"],
            "previous": base["score"],
            "visit": value,
            "parts": result.get("parts"),
            "score": engine.cumulative(base["score"], value),
        }

    checks = []
    for slug, name in engine.METHODS.items():
        checks.append(
            {"slug": slug, "name": name} | evaluate(slug, engine.single(packet, slug))
        )
    for slug, gap in paired.items():
        delta = (
            details["calibrated"]["additional"]["visit"]
            - details[slug]["additional"]["visit"]
        )
        if abs(delta - gap["delta"]) > 2e-6 or gap["lower"] > gap["upper"]:
            raise ValueError("Inconsistent paired difference")
    controls = [
        row(r["slug"], details[r["slug"]]["additional"]) for r in old["controls"]
    ]
    rows = []
    for slug, sha in manifest["files"].items():
        result = {}
        if sha:
            answer = read(root / "submissions" / f"{slug}.json", sha, engine.LIMIT)
            result = evaluate(slug, answer)
        rows.append(row(slug, result) | {"rank": None, "note": manifest["notes"][slug]})
    rank(rows)
    return {
        "packet_id": packet["packet_id"],
        "date": manifest["date"],
        "rows": rows,
        "controls": controls,
        "checks": checks,
        "paired": paired,
    }, details


def markdown(board):
    lines = [
        "# BioTwinBench · Pre-release scores",
        "",
        "Overall gives the [previous nine tests](../personal/LEADERBOARD.md) 90% of the weight and Next visit 10%. Higher scores are better. Repeating the last value earns 50 on Next visit. A blank result receives no rank.",
        "",
        "| Rank | Model | Overall / 100 | Previous 9 | Next visit |",
        "|---:|---|---:|---:|---:|",
    ]

    def fmt(x):
        return "—" if x is None else f"{x:.3f}"

    for r in board["rows"] + board["controls"]:
        lines.append(
            f"| {r.get('rank', 'Control') or '—'} | {r['name']} | {fmt(r['score'])} | {fmt(r['previous'])} | {fmt(r['visit'])} |"
        )
    lines += [
        "",
        "## Simulator and statistical comparisons",
        "",
        "Each entrant chose weights for the eight forecasts below. These rows test each forecast alone on the same 224 people. Errors are root mean square errors in kg. The final column compares the calibrated simulator with each alternative in points, with paired 95% resampling ranges.",
        "",
        "| Method | Next visit | Grip | Lean | Fat | Calibrated minus method |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in board["checks"]:
        v = board["paired"].get(r["slug"])
        gap = f"{v['delta']:+.3f} [{v['lower']:+.3f}, {v['upper']:+.3f}]" if v else "—"
        errors = " | ".join(fmt(r["rmse"][c]) for c in engine.CHANNELS)
        lines.append(f"| {r['name']} | {fmt(r['visit'])} | {errors} | {gap} |")
    lines += [
        "",
        "[Interpretation and limitations](../../spec/visit_results.md) · [Protocol](../../spec/visit_plan.md) · [Errors and repeat study](diagnostics.json) · [Paired and external comparisons](paired.json)",
        "",
        "## Run notes",
        "",
    ]
    lines.extend(f"- **{r['name']}** — {r['note']}" for r in board["rows"])
    return "\n".join(lines) + "\n"


def configure(parser):
    parser.add_argument("--archive", type=Path, default=default_root())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Replay and verify the official ten-test board",
    )
    mode.add_argument("--write-reports", action="store_true")
    mode.add_argument(
        "--example",
        action="store_true",
        help="Run the calibrated simulator on invented inputs",
    )
    mode.add_argument(
        "--forecast",
        type=Path,
        help="Run on local JSON with age, sex, first and second",
    )
    mode.add_argument(
        "--init", type=Path, help="Create a development packet for a new blend"
    )
    mode.add_argument(
        "--submission",
        type=Path,
        help="Evaluate a local blend without assigning a rank",
    )
    parser.set_defaults(func=command)


def simulate(root, data):
    if (
        not isinstance(data, dict)
        or set(data) != {"age", "sex", "first", "second"}
        or any(not isinstance(data[k], list) for k in ("first", "second"))
    ):
        raise ValueError("Expected age, sex and two arrays of grip, lean and fat in kg")
    result = forecast(read(root / "model.json"), **data)[0]
    return {
        "next_visit_kg": dict(zip(engine.CHANNELS, result, strict=True)),
        "scope": "Research model for one nominal wave. No clinical interpretation.",
    }


def command(args):
    root = args.archive
    if args.init or args.submission or args.example or args.forecast:
        packet, _, held, _ = verify(root)
        if args.init:
            args.init.mkdir(parents=True, exist_ok=False)
            for name in ("INSTRUCTIONS.md", "packet.json", "starter.json"):
                (args.init / name).write_bytes((root / name).read_bytes())
            (args.init / "answer.json").write_bytes(
                (root / "starter.json").read_bytes()
            )
            (args.init / "visit_engine.py").write_bytes(
                Path(engine.__file__).read_bytes()
            )
            print("Edit answer.json and run python3 -B visit_engine.py in", args.init)
            return 0
        if args.submission:
            answer = read(args.submission, limit=engine.LIMIT)
            output = {"unranked": engine.evaluate(packet, answer, held["additional"])}
        else:
            demo = {"age": 68, "sex": 2, "first": [25, 42, 21], "second": [24, 41, 22]}
            output = simulate(
                root, demo if args.example else read(args.forecast, limit=4096)
            )
            if args.example:
                output["invented_inputs"] = demo
    else:
        output, details = replay(root)
        for name, raw in (
            ("results.json", serialized(output)),
            ("diagnostics.json", serialized(details)),
            ("LEADERBOARD.md", markdown(output).encode()),
        ):
            path = root / name
            if path.is_symlink() or (args.check and path.read_bytes() != raw):
                raise ValueError(f"Changed report {name}")
            if args.write_reports:
                path.write_bytes(raw)
    print(serialized(output).decode(), end="")
    return 0
