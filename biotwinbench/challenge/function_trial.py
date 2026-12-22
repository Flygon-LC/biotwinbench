"""Replay individual organ-function predictions from frozen aggregate moments."""

import json
from pathlib import Path
from statistics import fmean

from .aging_passages import dump, locked, same
from .function_score import CONTROLS, TASKS, controls, evaluate, features, parse

COMMITMENT = "0e2b0404a0990de3b17ea8a37a5e699ccee681612c96f15842aef115a25e902b"
MANIFEST = "1e0ae686c050a609da8024d1a6f00acda9958106960fa99d5aed617be9e94d2e"


def study(root):
    plan = json.loads(locked(root / "commitment.json", COMMITMENT))
    for name, digest in plan["files"].items():
        if name.startswith("evals/"):
            locked(root / Path(name).name, digest)
        elif name.endswith("function_score.py"):
            locked(Path(__file__).with_name("function_score.py"), digest)
    packet = json.loads((root / "packet.json").read_bytes())
    panel = json.loads(locked(root / "external.json", plan["external"]))
    return plan["roster"], packet, panel["panels"]


def diagnostics(rows, weights, panels, development):
    """Zero selected coefficients in place of retraining on a different feature set."""
    refs = {r["id"]: r for r in rows}
    base = refs["base"]["score"]
    changes = {}
    for row in rows:
        key = row["id"]
        w = weights[key]
        ablations = {}
        for label, prefixes in (
            ("without_interactions", ("age_", "tissue_")),
            ("without_tissue", ("tissue_",)),
            ("without_telomere", ("telomere", "age_telomere", "tissue_telomere")),
        ):
            reduced = {
                task: [
                    0 if name.startswith(prefixes) else v
                    for name, v in zip(features(task), w[task], strict=True)
                ]
                for task in TASKS
            }
            ablations[label] = evaluate(reduced, panels)["score"]
        changes[key] = {
            "gain_over_body": row["score"] - base,
            **ablations,
            "omit_endpoint": {
                skip: 100
                * max(0.0, fmean(row["by_task"][t]["r2"] for t in TASKS if t != skip))
                for skip in TASKS
            },
        }
    wins = {
        t: all(
            refs["tissue"]["by_task"][t]["rmse"] < refs[r]["by_task"][t]["rmse"]
            for r in ("blood", "age")
        )
        for t in TASKS
    }
    # Centering via the fitted intercept and unit RMS make these correlations.
    similarity = {}
    for t in TASKS:
        n = len(features(t)) // 3
        c = development[t]["cross"]
        similarity[t] = {
            k: c[i + 1 + n][i + 1 + 2 * n] for i, k in enumerate(features(t)[:n])
        }
    return {
        "tissue_beats_both": wins,
        "keep_tissue_modifier": all(wins.values()),
        "development_age_tissue_correlations": similarity,
        "models": changes,
    }


def replay(root):
    roster, packet, panels = study(root)
    manifest = json.loads(locked(root / "manifest.json", MANIFEST))
    files = manifest["files"]
    folder = root / "submissions"
    if roster.keys() != files.keys() or {p.name for p in folder.iterdir()} != {
        f"{k}.json" for k, digest in files.items() if digest
    }:
        raise ValueError("Function submission inventory differs from the freeze")
    development = packet["development"]
    weights = controls(development)
    reference = [
        {"id": k, "model": name, **evaluate(weights[k], panels)}
        for k, name in CONTROLS.items()
    ]
    entries, unscored = [], []
    for k, name in roster.items():
        model = {"id": k, "model": name}
        if not files[k]:
            unscored.append({**model, "reason": "No submission"})
            continue
        raw = locked(folder / f"{k}.json", files[k])
        try:
            weights[k] = parse(raw, packet["packet_id"])
        except ValueError as exc:
            unscored.append({**model, "reason": str(exc)})
            continue
        entries.append({**model, **evaluate(weights[k], panels)})
    entries.sort(key=lambda r: (-r["score"], r["id"]))
    for i, row in enumerate(entries):
        row["rank"] = (
            entries[i - 1]["rank"]
            if i and row["score"] == entries[i - 1]["score"]
            else i + 1
        )
    report = {
        "track": packet["track"],
        "packet_id": packet["packet_id"],
        "entries": entries,
        "unscored": unscored,
        "controls": reference,
        "notes": manifest["notes"],
    }
    return report, diagnostics(entries + reference, weights, panels, development)


def markdown(report):
    lines = [
        "# Organ function across survey cycles",
        "",
        "[Interactive scores](https://labs.flygonlc.com/aging/bench#function) · [Protocol](../../spec/function_plan.md) · [Sources](../../spec/function_sources.md) · [Findings](../../spec/function_results.md) · [Sensitivity checks](diagnostics.json)",
        "",
        "Higher scores are better. Average the three held-out R² values equally, multiply by 100 and floor the total at zero. The change is in points over the common body reference. Errors are root mean square errors in the units measured. Lower errors are better. Controls are unranked.",
        "",
        "| Rank | Model | Score / 100 | Change | Knee N | Lung mL | Grip kg |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    base = next(r["score"] for r in report["controls"] if r["id"] == "base")
    for r in report["entries"] + report["controls"]:
        name = r["model"]
        if "rank" in r:
            name = f"[{name}](submissions/{r['id']}.json)"
        errors = " | ".join(f"{r['by_task'][k]['rmse']:.3f}" for k in TASKS)
        lines.append(
            f"| {r.get('rank', 'Control')} | {name} | {r['score']:.4f} | {r['score'] - base:+.4f} | {errors} |"
        )
    for r in report["unscored"]:
        lines.extend(["", f"{r['model']} was unscored. {r['reason']}"])
    lines.extend(["", "## Limits", "", *["- " + n for n in report["notes"]]])
    return "\n".join(lines) + "\n"


def command(args):
    root = args.archive
    if args.submission:
        _, packet, panels = study(root)
        result = evaluate(
            parse(args.submission.read_bytes(), packet["packet_id"]), panels
        )
    else:
        result, detail = replay(root)
        if args.check or args.write_reports:
            for name, data in (
                ("results.json", result),
                ("diagnostics.json", detail),
                ("LEADERBOARD.md", markdown(result)),
            ):
                path = root / name
                if args.check:
                    actual = path.read_text(encoding="utf-8")
                    if not same(
                        data, actual if isinstance(data, str) else json.loads(actual)
                    ):
                        raise ValueError(
                            f"Archived {name} differs from function replay"
                        )
                else:
                    path.write_text(
                        data if isinstance(data, str) else dump(data), encoding="utf-8"
                    )
    print(dump(result), end="")
    return 0
