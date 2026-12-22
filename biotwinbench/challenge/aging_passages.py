"""Offline replay of the six-line fibroblast study. No image libraries on the scoring path."""

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .aging_program import decode
from .passage_program import FEATURES, LINES, WINDOWS, predict
from .passage_score import beacon_round, controls, score

COMMITMENT = "292d7160b1e61067227c74154f3131793a07034fd45e248911591b5110de0c99"
DRAW = "00df979a81aa505ff8d231fb0df8c548fab47ec3977a9cad6db9fd9a285575a9"
BASELINES = {"persistence": "Persistence", "trend": "Linear trend"}


def locked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed study file {path.name}")
    return data


def public_inputs(root):
    plan = json.loads(locked(root / "commitment.json", COMMITMENT))
    for name, fingerprint in plan["files"].items():
        if name.startswith("biotwinbench/challenge/"):
            locked(Path(__file__).with_name(Path(name).name), fingerprint)
        elif name.startswith("evals/"):
            locked(root / Path(name).name, fingerprint)
    return plan, json.loads((root / "packet.json").read_bytes())


def study(root):
    draw = json.loads(locked(root / "draw.json", DRAW))
    if draw["round"] != beacon_round(draw["commit_time"]) or (
        hashlib.sha256(bytes.fromhex(draw["signature"])).hexdigest()
        != draw["randomness"]
    ):
        raise ValueError("Invalid beacon round or randomness")
    files = draw["files"]
    for name, fingerprint in files.items():
        locked(root / name, fingerprint)
    return draw, json.loads((root / "observations.json").read_bytes())


def grade(forecasts, observations, scales):
    return {
        part: score(forecasts, series, scales) for part, series in observations.items()
    }


def evaluate(packet, observations, data):
    result, sensitivity = predict(packet, decode(data))
    detail = grade(
        {k: v["base"] for k, v in result.items()}, observations, packet["scales"]
    )
    detail["freeze"] = score(
        {k: v["freeze"] for k, v in result.items()},
        observations["primary"],
        packet["scales"],
    )
    detail["sensitivity"] = sensitivity
    return detail


def summary(slug, model, detail, baseline):
    primary = detail["primary"]
    return {
        "id": slug,
        "model": model,
        "score": primary["score"],
        "repeat": detail["repeat"]["score"],
        "by_feature": primary["by_feature"],
        "lines_won": sum(primary["by_line"][k] < baseline[k] for k in LINES),
    }


def rank(entries):
    entries.sort(key=lambda row: (row["score"], row["id"]))
    for row in entries:
        row["rank"] = 1 + sum(other["score"] < row["score"] for other in entries)


def diagnostics(details, scales):
    """Secondary checks. No effect on the leaderboard or eligibility."""
    for detail in details.values():
        primary = detail["primary"]
        errors = {}
        for k in FEATURES:
            paired = [row for row in primary["cells"] if row["feature"] == k]
            errors[k] = fmean(
                fmean(
                    abs(r["center"] - r["observed"])
                    for r in paired
                    if r["line"] == line
                )
                for line in LINES
            )
        detail["diagnostics"] = {
            "mae": errors,
            "scaled_mae": fmean(errors[k] / scales[k] for k in FEATURES),
            "omit_line": {
                omit: fmean(v for k, v in primary["by_line"].items() if k != omit)
                for omit in LINES
            },
            "reference": fmean(primary["by_line"][k] for k in "DEF"),
            "disease_background": fmean(primary["by_line"][k] for k in "ABC"),
        }


def replay(root):
    plan, packet = public_inputs(root)
    draw, observed = study(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    submitted = root / "submissions"
    runs = manifest["runs"]
    if set(runs) != set(plan["models"]) or manifest["packet_id"] != plan["packet_id"]:
        raise ValueError("Different model roster or packet")
    expected = {f"{key}.json" for key, row in runs.items() if row["sha256"]}
    if {path.name for path in submitted.iterdir()} != expected:
        raise ValueError("Submission inventory mismatch")

    details = {
        key: grade(pred, observed, packet["scales"])
        for key, pred in controls(packet).items()
    }
    baseline = details["persistence"]["primary"]["by_line"]
    comparison = [summary(k, v, details[k], baseline) for k, v in BASELINES.items()]
    entries, unscored = [], []
    for slug, model in plan["models"].items():
        run = runs[slug]
        if run["sha256"] is None:
            unscored.append({"model": model, "reason": run["reason"]})
            continue
        raw = locked(submitted / f"{slug}.json", run["sha256"])
        try:
            details[slug] = evaluate(packet, observed, raw)
        except ValueError as error:
            unscored.append({"model": model, "reason": f"Invalid program. {error}"})
            continue
        row = summary(slug, model, details[slug], baseline)
        row.update(ablation=details[slug]["freeze"]["score"], note=run["note"])
        entries.append(row)
    rank(entries)
    diagnostics(details, packet["scales"])
    board = {
        "track": plan["track"],
        "packet_id": plan["packet_id"],
        "draw": draw["randomness"],
        "features": list(FEATURES),
        "lines": len(LINES),
        "windows": len(WINDOWS),
        "entries": entries,
        "controls": comparison,
        "unscored": unscored,
        "disclosure": manifest["disclosure"],
    }
    return board, details


def markdown(board, details):
    lines = [
        "# Predicting later passages of human fibroblasts",
        "",
        (
            "[Interactive leaderboard](https://labs.flygonlc.com/aging/bench#passages) · "
            "[Methods and sources](../../spec/aging_passages.md) · [Locked protocol](../../spec/aging_passages_plan.md)"
        ),
        "",
        (
            "Lower scores are better. Each model predicts six measurements from the same six lines. "
            "The first three measurements come from newly selected tiles of public images. "
            "The other three are previously published assays. Equal weight goes to each measurement. "
            "The score penalizes point errors, wide intervals and misses outside the intervals."
        ),
        "",
        "| Rank | Model | Overall | Images | Assays | Lines beating persistence | Other tiles | Frozen pools |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in board["entries"] + board["controls"]:
        f = row["by_feature"]
        name = row["model"]
        freeze = "—"
        if "rank" in row:
            name = f"[{name}](submissions/{row['id']}.json)"
            freeze = f"{row['ablation']:.4f}"
        lines.append(
            f"| {row.get('rank', 'Control')} | {name} | {row['score']:.4f} | "
            f"{fmean(f[k] for k in FEATURES[:3]):.4f} | {fmean(f[k] for k in FEATURES[3:]):.4f} | "
            f"{row['lines_won']}/6 | {row['repeat']:.4f} | {freeze} |"
        )
    for row in board["unscored"]:
        lines.extend(["", f"Unranked · {row['model']} · {row['reason']}"])
    lines.extend(
        [
            "",
            "## Score by measurement",
            "",
            "| Model | " + " | ".join(FEATURES) + " |",
            "|---|" + "---:|" * len(FEATURES),
        ]
    )
    for row in board["entries"] + board["controls"]:
        values = " | ".join(f"{row['by_feature'][k]:.4f}" for k in FEATURES)
        lines.append(f"| {row['model']} | {values} |")
    lines.extend(
        [
            "",
            "## Sensitivity checks",
            "",
            (
                "These additional comparisons leave ranks unchanged. Scaled point error drops the interval terms. "
                "The last column shows the range of scores after dropping each line in turn. "
                "The two groups have only three lines each."
            ),
            "",
            "| Model | Scaled point error | Reference | Disease background | Omit one line |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in board["entries"] + board["controls"]:
        checks = details[row["id"]]["diagnostics"]
        omit = checks["omit_line"].values()
        lines.append(
            f"| {row['model']} | {checks['scaled_mae']:.4f} | {checks['reference']:.4f} | "
            f"{checks['disease_background']:.4f} | {min(omit):.4f}–{max(omit):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            board["disclosure"],
            "",
            (
                "The second set of tiles comes from the same fields. Assays stay fixed. "
                "The frozen run holds cycling, stressed and arrested fractions at passage 22. "
                "Both checks are diagnostic. Neither affects rank."
            ),
            "",
        ]
    )
    for row in board["entries"]:
        if row["note"]:
            lines.append(f"- **{row['model']}** · {row['note']}")
    return "\n".join(lines) + "\n"


def same(a, b):
    """Allow last-bit platform differences in numerical reports only."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def dump(obj):
    return json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False) + "\n"


def command(args):
    root = args.archive
    if args.trajectory or args.submission:
        _, packet = public_inputs(root)
        if args.trajectory:
            models, effects = predict(packet, decode(args.trajectory.read_bytes()))
            output = {"forecasts": models, "sensitivity": effects}
        else:
            _, observations = study(root)
            output = evaluate(packet, observations, args.submission.read_bytes())
        print(dump(output), end="")
        return 0
    results, details = replay(root)
    for name, data in [
        ("results.json", results),
        ("predictions.json", details),
        ("LEADERBOARD.md", markdown(results, details)),
    ]:
        file = root / name
        if args.check:
            actual = file.read_text(encoding="utf-8")
            if not same(data, actual if isinstance(data, str) else json.loads(actual)):
                raise ValueError(f"Archived {name} differs from replay")
        if args.write_reports:
            file.write_text(
                data if isinstance(data, str) else dump(data), encoding="utf-8"
            )
    print(dump(results), end="")
    return 0
