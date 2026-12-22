"""Replay the retired adult simulation pilot, including rejection gates and controls."""

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .aging_program import Program, decode, predictions, validate_program

COMMITMENT = "06474e85b6b439cc60b14a963a28cdd4c0e1a4bfc03ba0a599c3b749e1eb892e"
RUN_LOG = "29b7754756619aa2b3c7ff9731449634b7700e6dd8272d703860098d49ec8425"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(data):
    return sha(
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )


def _verify(ok, message):
    if not ok:
        raise ValueError(message)


def load_driver(root):
    raw = (root / "commitment.json").read_bytes()
    _verify(sha(raw) == COMMITMENT, "Changed study commitment")
    study = json.loads(raw)
    for name, fingerprint in study["driver_sha256"].items():
        _verify(
            sha(Path(__file__).with_name(name).read_bytes()) == fingerprint,
            f"Changed public driver {name}",
        )
    packet = decode((root / "packet.json").read_bytes())
    public = {key: value for key, value in packet.items() if key != "packet_id"}
    _verify(
        digest(public) == packet.get("packet_id") == study["packet_id"],
        "Changed packet",
    )
    return study, packet


def load_study(root):
    study, packet = load_driver(root)
    observed = decode((root / "observations.json").read_bytes())
    simple = decode((root / "simple.json").read_bytes())
    _verify(
        digest(observed) == study["observations_sha256"], "Changed human observations"
    )
    _verify(digest(simple) == study["simple_sha256"], "Changed control")
    return study, packet, observed, simple


def score_battery(battery, observed, projected, radius):
    """Use unrounded distances for every decision, including interval endpoints."""
    distances = [abs(x - y) for x, y in zip(observed, projected, strict=True)]
    n, tolerance = battery["n"], battery["tolerance"]
    _verify(len(distances) == n, "Missing comparison")
    mae, maximum = fmean(distances), max(distances)
    covered = sum(d <= radius for d in distances)
    passed = mae <= tolerance and maximum <= 2 * tolerance and 4 * covered >= 3 * n
    score = {
        "mae": round(mae, 9),
        "max_error": round(maximum, 9),
        "coverage": covered,
        "passed": passed,
    }
    detail = {
        "prediction": [round(x, 9) for x in projected],
        "radius": radius,
        "mean_interval_score": round(
            2 * radius + 10 * fmean(max(0, d - radius) for d in distances), 9
        ),
    }
    return score, detail, mae / tolerance


class _FrozenCells(Program):
    """Post hoc sensitivity only. Keep age, tissue, sex and latent dynamics running."""

    def advance(self, env):
        state, flows = super().advance(env)
        for key in ("healthy", "stressed", "arrested", "vacant"):
            state[key] = env[key]
        return state, flows


def frozen_organ_indices(answer, packet):
    # Suppress annual cell transfers. Load follows the frozen arrested fractions.
    # Telomeres and mutations still advance, including any feedback from cell pools.
    model = _FrozenCells(answer, packet)
    histories = [model.simulate(sex) for sex in (0, 1)]
    grip = []
    for rows in histories:
        grip.extend(
            100 * rows[a]["muscle"]["grip"] / rows[30]["muscle"]["grip"]
            for a in range(20, 81, 10)
            if a != 30
        )

    def pwv(age):
        return fmean(rows[age]["aorta"]["pwv"] for rows in histories)

    return {
        "grip": grip,
        "artery": [100 * pwv(a) / pwv(30) for a in range(20, 81, 5) if a != 30],
    }


def _sensitivity(answer, packet, observed, projected):
    try:
        indices = frozen_organ_indices(answer, packet)
        if not all(math.isfinite(v) for series in indices.values() for v in series):
            return None
        return {
            k: {
                "mean_change": round(
                    fmean(
                        abs(a - b) for a, b in zip(values, projected[k], strict=True)
                    ),
                    9,
                ),
                "frozen_mae": round(
                    fmean(abs(a - b) for a, b in zip(values, observed[k], strict=True)),
                    9,
                ),
            }
            for k, values in indices.items()
        }
    except (ValueError, ArithmeticError):
        # The extra experiment need not be supported by a valid submitted model.
        return None


def _grade(slug, name, packet, observed, raw):
    row = {
        "slug": slug,
        "model": name,
        "valid": False,
        "rank": None,
        "passed": 0,
        "error": None,
        "reason": None,
        "scores": {},
    }
    if slug == "flat":
        projected = {
            "telomere": [8, 0] * 4,
            "mutations": [0] * 4,
            "rna": [0] * 24,
            "grip": [100] * 12,
            "artery": [100] * 12,
            "recovery": [0] * 15,
        }
        radius = {b["id"]: 1.5 * b["tolerance"] for b in packet["batteries"]}
    elif raw is None:
        row["reason"] = "No submission received"
        return row, {}
    else:
        try:
            answer = decode(raw)
            projected = predictions(answer, packet)
            radius = answer["radius"]
        except (ValueError, ArithmeticError, RecursionError) as exc:
            row["reason"] = str(exc)[:500] or "Invalid simulation"
            return row, {}
    details, errors = {}, []
    for b in packet["batteries"]:
        key = b["id"]
        score, details[key], error = score_battery(
            b, observed[key], projected[key], radius[key]
        )
        row["scores"][key] = score
        row["passed"] += int(score["passed"])
        errors.append(error)
    if slug != "flat":
        details["frozen_cell_pools"] = _sensitivity(answer, packet, observed, projected)
    row.update(valid=True, error=round(fmean(errors), 9))
    return row, details


def _rank(rows):
    rows.sort(key=lambda r: (not r["valid"], -r["passed"], r["error"], r["slug"]))
    for rank, row in enumerate(rows, 1):
        if row["valid"]:
            row["rank"] = rank


def replay(root):
    study, packet, observed, simple = load_study(root)
    raw = (root / "plan.json").read_bytes()
    _verify(sha(raw) == RUN_LOG, "Changed run log")
    plan = decode(raw)
    models = study["models"]
    records = plan["model_runs"]
    _verify(set(records) == set(models), "Unexpected model roster")
    folder = root / "submissions"
    names = {s + ".json" for s in models if records[s]["sha256"] is not None}
    _verify(
        names == {p.name for p in folder.iterdir()}, "Unexpected submission inventory"
    )
    rows, controls, details = [], [], {}
    for slug, name in models.items():
        path = folder / (slug + ".json")
        data = None
        if path.name in names:
            data = path.read_bytes()
            _verify(
                sha(data) == records[slug]["sha256"], f"Changed submission for {name}"
            )
        row, details[slug] = _grade(slug, name, packet, observed, data)
        rows.append(row)
    _rank(rows)
    for slug, name in study["controls"].items():
        row, details[slug] = _grade(
            slug, name, packet, observed, json.dumps(simple).encode()
        )
        _verify(row["valid"], "Control failed consistency checks")
        controls.append(row)
    report = {
        "track": packet["track"],
        "packet_id": packet["packet_id"],
        "batteries": packet["batteries"],
        "rows": rows,
        "controls": controls,
        "notes": plan["notes"],
    }
    return report, details


def markdown(report):
    lines = [
        "# Executable aging simulations · pilot 1",
        "",
        (
            "Six entrants submitted equations that run from age 20 to 90. We compared their predictions with "
            "75 published group measurements and derived contrasts. Each of six tests requires low mean "
            "and worst-case errors and interval coverage. Failed consistency checks disqualify an entry."
        ),
        "",
        (
            "[Interactive results](https://labs.flygonlc.com/aging/bench#simulation) · "
            "[Sources and limitations](../../spec/aging_simulation.md) · [Rules](packet.json) · "
            "[Predictions and interval scores](predictions.json) · [Human references](observations.json)"
        ),
        "",
        "Lower scaled error breaks ties. Controls are unranked. No score measures the fraction of aging understood.",
        "",
        "| Rank | Model | Tests passed | Scaled error | Passed tests |",
        "|---:|---|---:|---:|---|",
    ]
    panel = report["rows"] + report["controls"]
    for entry in panel:
        slug, name = entry["slug"], entry["model"]
        if not entry["valid"]:
            lines.append(f"| — | {name} | Unranked | — | {entry['reason']} |")
            continue
        if entry["rank"]:
            name = f"[{name}](submissions/{slug}.json)"
        passed = [
            b["label"]
            for b in report["batteries"]
            if entry["scores"][b["id"]]["passed"]
        ]
        lines.append(
            f"| {entry['rank'] or '—'} | {name} | {entry['passed']}/6 | "
            f"{entry['error']:.4f} | {', '.join(passed) or '—'} |"
        )
    lines += [
        "",
        "## What each simulator missed",
        "",
        "Errors use the original units. Coverage counts observations within the submitted intervals.",
    ]
    for b in report["batteries"]:
        lines += [
            "",
            f"### {b['label']} · {b['unit']}",
            "",
            (
                f"Mean error limit {b['tolerance']:g}, maximum {2 * b['tolerance']:g}. "
                f"At least {(3 * b['n'] + 3) // 4} of {b['n']} must be covered."
            ),
            "",
            "| Model | Mean absolute error | Maximum | Covered | Pass |",
            "|---|---:|---:|---:|---|",
        ]
        for entry in panel:
            if entry["valid"]:
                s = entry["scores"][b["id"]]
                lines.append(
                    f"| {entry['model']} | {s['mae']:.4f} | {s['max_error']:.4f} | "
                    f"{s['coverage']}/{b['n']} | {'Yes' if s['passed'] else 'No'} |"
                )
    lines += ["", "## Limits", "", *["- " + note for note in report["notes"]], ""]
    return "\n".join(lines)


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def trajectory(packet, raw):
    """Export annual states and daily recovery without loading reference outcomes."""
    submission = decode(raw)
    program = Program(submission, packet)
    histories = validate_program(program)
    visits = []
    for case in packet["visits"]:
        days = list(range(1, max(case["days"]) + 1))
        values = [
            program.acute(
                histories[sex][case["age"]][case["tissue"]], case["deficit"], days
            )
            for sex in case["sexes"]
        ]
        visits.append(
            {
                **case,
                "recovery_pct_from_day_zero": [
                    0.0,
                    *map(fmean, zip(*values, strict=True)),
                ],
            }
        )
    return {
        "packet_id": packet["packet_id"],
        "hypothesis": submission["hypothesis"],
        "scope": "Simulated states under submitted equations. No measured outcomes or individual predictions.",
        "annual": {"male": histories[0], "female": histories[1]},
        "visits": visits,
    }


def command(args):
    if args.trajectory:
        _, packet = load_driver(args.archive)
        print(_json(trajectory(packet, args.trajectory.read_bytes())), end="")
        return 0
    if args.submission:
        _, packet, observed, _ = load_study(args.archive)
        row, details = _grade(
            "candidate",
            "Local submission",
            packet,
            observed,
            args.submission.read_bytes(),
        )
        print(_json({"row": row, "details": details}), end="")
        return 0 if row["valid"] else 1
    report, details = replay(args.archive)
    artifacts = {
        "results.json": _json(report),
        "predictions.json": _json(details),
        "LEADERBOARD.md": markdown(report),
    }
    if args.check:
        for filename, expected in artifacts.items():
            _verify(
                (args.archive / filename).read_text(encoding="utf-8") == expected,
                f"Archived {filename} does not match replay",
            )
    if args.write_reports:
        for filename, expected in artifacts.items():
            (args.archive / filename).write_text(expected, encoding="utf-8")
    print(artifacts["results.json"], end="")
    return 0
