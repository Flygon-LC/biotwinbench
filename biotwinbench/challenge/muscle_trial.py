"""Replay the locked human muscle recovery comparison without participant data."""

import json
from pathlib import Path
from statistics import fmean

from ..simulators import aging_muscle
from .aging_passages import dump, locked, same
from .muscle_program import loss, parse, run

COMMITMENT = "eb6c7eae40220d3d0413e4c57664c09a62a55c28735967e26c767ff3000d2551"
MANIFEST = "ba4b881c6d40b3bd0dd0a8767e07fe5f0dad3cb94e7cf6c5d3c32d1ee72f14ea"
BASELINES = {
    "persistence": "No recovery",
    "return": "Return to baseline",
    "exponential": "Exponential",
    "frozen": "Frozen site model",
    "size_only": "Fast size only",
    "fast": "Fast size and quality",
}
METRICS = ("score", "size_mae", "strength_mae")


def inputs(arm):
    """Construct the entire input to a submission without any follow-up values."""
    return {
        **{key: arm[key] for key in ("age", "days", "mode", "measure", "unload")},
        "size0": 100 * arm["size"][1] / arm["size"][0],
        "force0": 100 * arm["force"][1] / arm["force"][0],
    }


def forecast(packet, arms, raw):
    program = parse(raw, packet["packet_id"])
    for case in packet["development"] + packet["probes"]:
        run(program, case)
    return [run(program, inputs(arm)) for arm in arms]


def measurement(center, radius, baseline, observed):
    actual = 100 * observed / baseline
    error = abs(center - actual)
    return {
        "center": center,
        "radius": radius,
        "actual": actual,
        "error": error,
        "native_prediction": baseline * center / 100,
        "native_error": baseline * error / 100,
        "covered": error <= radius,
        "score": loss(center, radius, actual),
    }


def average(rows):
    """Average children equally, while keeping absolute coverage counts."""
    return {
        **{k: fmean(row[k] for row in rows) for k in METRICS},
        "covered": sum(row["covered"] for row in rows),
    }


def grade(arms, forecasts):
    studies = {}
    details = []
    for arm, pred in zip(arms, forecasts, strict=True):
        visits = []
        for i, day in enumerate(arm["days"], start=2):
            size, strength = (
                measurement(*pair, arm[key][0], arm[key][i])
                for key, pair in zip(("size", "force"), pred[day], strict=True)
            )
            details.append(
                {
                    "study": arm["study"],
                    "arm": arm["id"],
                    "day": day,
                    "units": arm["units"],
                    "size": size,
                    "strength": strength,
                }
            )
            visits.append(
                {
                    "score": (size["score"] + strength["score"]) / 2,
                    "size_mae": size["error"],
                    "strength_mae": strength["error"],
                    "covered": int(size["covered"]) + int(strength["covered"]),
                }
            )
        studies.setdefault(arm["study"], []).append(average(visits))
    by_study = {name: average(rows) for name, rows in studies.items()}
    omit = {
        name: fmean(row["score"] for k, row in by_study.items() if k != name)
        for name in studies
    }
    return {
        **average(list(by_study.values())),
        "by_study": by_study,
        "omit": omit,
    }, details


def rank(entries):
    entries.sort(key=lambda e: (e["score"], e["id"]))
    for row in entries:
        row["rank"] = 1 + sum(r["score"] < row["score"] for r in entries)


def compare(arms):
    """Apply the same judgmental uncertainty widths to every point control."""
    forecasts = {k: [] for k in BASELINES}
    for arm in arms:
        for key, values in aging_muscle.controls(inputs(arm)).items():
            forecasts[key].append(
                {day: ((s, 6.0), (f, 12.0)) for day, (s, f) in values.items()}
            )
    return forecasts


def study(root):
    lock = json.loads(locked(root / "commitment.json", COMMITMENT))
    for name, fingerprint in lock["sources"].items():
        if name.startswith("biotwinbench/challenge/"):
            locked(Path(__file__).with_name(Path(name).name), fingerprint)
    packet = json.loads(locked(root / "packet.json", lock["packet"]))
    arms = json.loads(locked(root / "observations.json", lock["observations"]))
    return lock["roster"], packet, arms


def replay(root):
    roster, packet, arms = study(root)
    manifest = json.loads(locked(root / "manifest.json", MANIFEST))
    folder = root / "submissions"
    files = manifest["files"]
    if set(files) != set(roster) or {p.name for p in folder.iterdir()} != {
        f"{k}.json" for k, v in files.items() if v
    }:
        raise ValueError("Muscle round inventory mismatch")
    entries, unscored, controls, details = [], [], [], {}
    for key, model in roster.items():
        record = {"id": key, "model": model}
        if not files[key]:
            unscored.append({**record, "reason": "No submission received"})
            continue
        raw = locked(folder / f"{key}.json", files[key])
        try:
            predictions = forecast(packet, arms, raw)
        except ValueError as exc:
            unscored.append({**record, "reason": str(exc)})
            continue
        summary, details[key] = grade(arms, predictions)
        entries.append({**record, **summary})
    rank(entries)
    for key, predictions in compare(arms).items():
        summary, details[key] = grade(arms, predictions)
        controls.append({"id": key, "model": BASELINES[key], **summary})
    return {
        "track": packet["track"],
        "packet_id": packet["packet_id"],
        "studies": list(dict.fromkeys(a["study"] for a in arms)),
        "arms": len(arms),
        "visits": sum(len(a["days"]) for a in arms),
        "entries": entries,
        "unscored": unscored,
        "controls": controls,
        "notes": manifest["notes"],
    }, details


def diagnostics(report, details, arms):
    """Descriptive checks only. Do not use these to choose the primary ranking."""
    # Remove the tissue-dependent speed adjustment without fitting anything.
    calendar = []
    for arm in arms:
        rows = aging_muscle.simulate(inputs(arm), coupled=False)["trajectory"]
        calendar.append(
            {
                d: ((rows[d]["size"], 6.0), (rows[d]["strength"], 12.0))
                for d in arm["days"]
            }
        )
    unlinked, _ = grade(arms, calendar)
    controls = {r["id"]: r for r in report["controls"]}
    fast = controls["fast"]
    differences = {
        name: {key: fast[key] - row[key] for key in METRICS[1:]}
        for name, row in {**controls, "calendar": unlinked}.items()
        if name != "fast"
    }
    # This is the point comparison specified in the plan. The fast size-only
    # control has exactly the same size readout, so compare strength alone.
    better = (
        all(
            differences[name][key] < 0
            for name in ("persistence", "return", "exponential", "frozen")
            for key in METRICS[1:]
        )
        and differences["size_only"]["strength_mae"] < 0
    )

    def fixed_width(visits):
        """Score the same centers with the controls’ interval half-widths."""
        forecasts = {}
        for v in visits:
            group = forecasts.setdefault((v["study"], v["arm"]), {})
            group[v["day"]] = (
                (v["size"]["center"], 6.0),
                (v["strength"]["center"], 12.0),
            )
        summary, _ = grade(arms, [forecasts[a["study"], a["id"]] for a in arms])
        return {"score": summary["score"], "covered": summary["covered"]}

    def period(visits):
        result = {}
        for label, subset in (
            ("days_1_to_28", [v for v in visits if v["day"] <= 28]),
            ("days_29_to_120", [v for v in visits if v["day"] > 28]),
        ):
            result[label] = {
                "visits": len(subset),
                "studies": sorted({v["study"] for v in subset}),
                **{
                    k: {
                        "mae": fmean(v[k]["error"] for v in subset),
                        "mean_interval_width": 2
                        * fmean(v[k]["radius"] for v in subset),
                        "covered": sum(v[k]["covered"] for v in subset),
                    }
                    for k in ("size", "strength")
                },
            }
        return result

    return {
        "scope": "Secondary checks. Periods weight visits equally and differ in study mix. Negative differences favor the fast model.",
        "fast_minus_control": differences,
        # Several entrants named these cohorts. Omit both together as a
        # secondary recall check without suggesting the remainder is unseen.
        "excluding_suetta_and_vigelso": {
            r["id"]: average([r["by_study"][k] for k in ("Lim", "Franchi", "Lagacé")])
            for r in report["entries"] + report["controls"]
        },
        # Franchi explicitly identifies the Sarto cohort in its Methods.
        "excluding_suetta_vigelso_and_franchi": {
            r["id"]: average([r["by_study"][k] for k in ("Lim", "Lagacé")])
            for r in report["entries"] + report["controls"]
        },
        "passes_point_comparison": better,
        "without_tissue_clock": unlinked,
        "fixed_control_widths": {k: fixed_width(v) for k, v in details.items()},
        "by_period": {key: period(visits) for key, visits in details.items()},
    }


def markdown(report):
    lines = [
        "# Human muscle recovery",
        "",
        "[Interactive scores](https://labs.flygonlc.com/aging/bench#muscle) · [Sources](../../spec/muscle_measurements.md) · [Protocol](../../spec/muscle_plan.md) · [All predictions](predictions.json) · [Secondary checks](diagnostics.json)",
        "",
        "Each model supplied one daily simulator before receiving any test inputs. Five published studies contribute equally. Lower interval scores are better. Size and strength errors are mean absolute errors in points of each measurement’s own baseline. Coverage counts the 26 endpoints inside nominal 80% intervals. Controls have fixed half-widths of 6 and 12 points.",
        "",
        "| Rank | Model | Interval score ↓ | Size error | Strength error | Covered |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in report["entries"] + report["controls"]:
        name = r["model"]
        if "rank" in r:
            name = f"[{name}](submissions/{r['id']}.json)"
        lines.append(
            f"| {r.get('rank', 'Control')} | {name} | {r['score']:.4f} | {r['size_mae']:.3f} | {r['strength_mae']:.3f} | {r['covered']}/26 |"
        )
    for r in report["unscored"]:
        lines.extend(["", f"{r['model']} was unscored. {r['reason']}"])
    lines.extend(
        [
            "",
            "## Score when one study is omitted",
            "",
            "| Model | " + " | ".join(report["studies"]) + " |",
            "|---|" + "---:|" * len(report["studies"]),
        ]
    )
    for r in report["entries"] + report["controls"]:
        scores = " | ".join(f"{r['omit'][name]:.4f}" for name in report["studies"])
        lines.append(f"| {r['model']} | {scores} |")
    lines.extend(["", "## Limits", "", *["- " + n for n in report["notes"]]])
    lines.append(
        "- Opus recalled initial losses of roughly 28% and 23%, close to the Vigelsø inputs. "
        "Carbon recalled approximate starting and follow-up values for Suetta, Vigelsø and Sarto. "
        "Franchi and Sarto share strength observations. "
        "See the [additional study omissions](../../spec/muscle_results.md) for this overlap."
    )
    return "\n".join(lines) + "\n"


def command(args):
    root = args.archive
    if args.case:
        result = aging_muscle.simulate(json.loads(args.case.read_bytes()))
    elif args.submission:
        _, packet, arms = study(root)
        summary, details = grade(
            arms, forecast(packet, arms, args.submission.read_bytes())
        )
        result = {"summary": summary, "predictions": details}
    else:
        result, details = replay(root)
        if not (args.check or args.write_reports):
            print(dump(result), end="")
            return 0
        _, _, arms = study(root)
        for name, data in (
            ("results.json", result),
            ("predictions.json", details),
            ("diagnostics.json", diagnostics(result, details, arms)),
            ("LEADERBOARD.md", markdown(result)),
        ):
            path = root / name
            if args.check:
                actual = path.read_text(encoding="utf-8")
                if not same(
                    data, actual if isinstance(data, str) else json.loads(actual)
                ):
                    raise ValueError(f"Archived {name} differs from muscle replay")
            if args.write_reports:
                path.write_text(
                    data if isinstance(data, str) else dump(data), encoding="utf-8"
                )
    print(dump(result), end="")
    return 0
