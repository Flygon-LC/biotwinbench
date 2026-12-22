"""Replay the retired aging pilot from locked cases, labels and raw entries."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import fmean

from ..grader import _is_finite_number
from .aging_recovery import (
    CLASSES,
    MEASURES,
    RESPONSE_RULES,
    RULES,
    SERIAL_CLASSES,
    SERIAL_RULES,
    _check_answer,
    controls,
    digest,
    generate,
    grade,
)
from .rounds import load_object


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    try:
        return load_object(path)
    except RecursionError as exc:
        raise ValueError(f"Excessive nesting in {path}") from exc


def _stability(models):
    """Drop each organ once, keeping matched cases for all contestants."""
    if not models:
        return {}
    organs = sorted({case["organ"] for case in models[0]["cases"].values()})

    def excluding(row, organ):
        return fmean(c["score"] for c in row["cases"].values() if c["organ"] != organ)

    result = {}
    for organ in organs:
        scores = {row["model"]: excluding(row, organ) for row in models}
        result[organ] = {
            "leaders": [
                name for name, v in scores.items() if v == max(scores.values())
            ],
            "scores": scores,
        }
    return result


def _age_split(rows, packet):
    """Describe extrapolation after grading, keeping the full-packet ranking."""
    cutoff = max(case["age"] for case in packet["train"])
    groups = {}
    for name, older in (("through_max", False), ("above_max", True)):
        ids = [r["id"] for r in packet["test"] if (r["age"] > cutoff) == older]
        errors = {}
        for row in rows:
            cases = [row["cases"][key] for key in ids]
            if cases:
                errors[row["model"]] = {
                    "recovery_mae_pp": fmean(c["recovery_error_pp"] for c in cases),
                    "persistent_mae_pp": fmean(c["persistent_error_pp"] for c in cases),
                }
        groups[name] = {"n": len(ids), "errors": errors}
    return {"max_train_age": cutoff, **groups}


def _by_mechanism(rows, truth):
    """Count correct calls by true class, including misses in each denominator."""
    groups = {}
    for name in reversed(SERIAL_CLASSES):  # Unchanged and impaired autophagy first.
        ids = [key for key, answer in truth.items() if answer["mechanism"] == name]
        groups[name] = {
            "case_ids": sorted(ids),
            "n": len(ids),
            "correct": {
                row["model"]: sum(row["cases"][key]["correct"] for key in ids)
                for row in rows
            },
        }
    return groups


def _check_serial_case(case):
    readings = case["autophagy"]
    if (
        not isinstance(readings, list)
        or len(readings) != 3
        or not all(_is_finite_number(x) and 0 <= x <= 1 for x in readings)
        or not _is_finite_number(case["hit_fraction"])
        or not 0 < case["hit_fraction"] <= 1
        or type(case["age"]) is not int
        or not isinstance(case["organ"], str)
        or not all(
            _is_finite_number(x)
            for field in ("before", "delta1", "delta2")
            for x in case[field].values()
        )
        or not 0 < case["before"]["functional"] <= 1
    ):
        raise ValueError("Invalid serial recovery observations")


def _check_masked_cases(packet, truth, *, serial):
    observations = ("before", "delta1", "delta2") if serial else ("before", "delta1")
    fields = {"id", "organ", "age", "hit_fraction", *observations}
    if serial:
        fields.add("autophagy")
    for split in ("train", "test"):
        expected_fields = fields | {"answer"} if split == "train" else fields
        for case in packet[split]:
            if set(case) != expected_fields or any(
                not isinstance(case[k], dict) or set(case[k]) != set(MEASURES)
                for k in observations
            ):
                raise ValueError("Invalid masked recovery observations")
            if serial:
                _check_serial_case(case)
                answer = case["answer"] if split == "train" else truth[case["id"]]
                _check_answer(answer, SERIAL_CLASSES)
    if serial:
        train = Counter(row["answer"]["mechanism"] for row in packet["train"])
        test = Counter(row["mechanism"] for row in truth.values())
        if train != dict.fromkeys(SERIAL_CLASSES, 10) or test != dict.fromkeys(
            SERIAL_CLASSES, 4
        ):
            raise ValueError("Invalid mechanism inventory")


def replay(directory, *, regenerate=False, workers=1):
    """Recompute every score. Optionally integrate all pairs from the retired seed."""
    directory = Path(directory)
    plan = _read(directory / "plan.json")
    required = {"packet_id", "key_sha256", "seed", "models", "submissions", "unscored"}
    if (
        not required <= plan.keys()
        or not all(
            isinstance(plan[k], dict) for k in ("models", "submissions", "unscored")
        )
        or not isinstance(plan.get("isolation"), str)
        or not plan["isolation"].strip()
        or not isinstance(plan["seed"], str)
    ):
        raise ValueError("Invalid recovery plan")
    version = plan.get("version", 1)
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Unknown recovery round")
    if version >= 2:
        commitment = _read(directory / "commitment.json")
        locked = {
            "packet_id",
            "key_sha256",
            "models",
            "version",
            "controls",
            "date",
            "requested_effort",
            "instructions",
        }
        if set(commitment) != locked or any(
            plan.get(k) != value for k, value in commitment.items()
        ):
            raise ValueError("Plan no longer matches the pre-round commitment")
    packet = _read(directory / "packet.json")
    truth = _read(directory / "key.json")
    expected = digest({k: v for k, v in packet.items() if k != "packet_id"})
    if (
        packet.get("packet_id") != expected
        or expected != plan.get("packet_id")
        or digest(truth) != plan.get("key_sha256")
    ):
        raise ValueError("Packet or answer key does not match the pilot plan")
    classes = SERIAL_CLASSES if version == 3 else CLASSES
    train_n, test_n = 10 * len(classes), 4 * len(classes)
    rules = {1: RULES, 2: RESPONSE_RULES, 3: SERIAL_RULES}
    if (
        packet.get("rules") != rules[version]
        or not isinstance(packet.get("test"), list)
        or not isinstance(packet.get("train"), list)
        or not isinstance(packet.get("choices"), dict)
        or not all(
            isinstance(row, dict) and isinstance(row.get("id"), str)
            for row in packet["train"] + packet["test"]
        )
        or len(truth) != test_n
        or len(packet["test"]) != test_n
        or len(packet["train"]) != train_n
        or {row["id"] for row in packet["test"]} != set(truth)
        or any("answer" in row for row in packet["test"])
        or len({row["id"] for row in packet["train"] + packet["test"]})
        != train_n + test_n
        or packet["choices"] != {name: list(spec) for name, spec in classes.items()}
    ):
        raise ValueError("Invalid case inventory")
    if version >= 2:
        _check_masked_cases(packet, truth, serial=version == 3)
    if regenerate:
        regenerated, answers = generate(plan["seed"], workers=workers, version=version)
        if regenerated != packet or answers != truth:
            raise ValueError(
                "Case generation disagrees with the archived observations or labels"
            )
    folder = directory / "submissions"
    entries = plan["submissions"]
    missing = plan["unscored"]
    comparison = controls(packet)
    if list(comparison) != plan.get("controls"):
        raise ValueError("Unexpected control inventory")
    names = plan["models"]
    notes = plan.get("protocol_notes", {})
    if (
        set(names) != set(entries) | set(missing)
        or set(entries) & set(missing)
        or not all(
            isinstance(v, str) and v.strip()
            for v in [*names.values(), *missing.values()]
        )
        or not entries
        or not isinstance(notes, dict)
        or not notes.keys() <= entries.keys()
        or not all(isinstance(note, str) and note.strip() for note in notes.values())
        or len(set(names.values())) != len(names)
        or set(names.values()) & set(plan["controls"])
        or not all(re.fullmatch(r"[a-z0-9_]+", slug) for slug in names)
        or folder.is_symlink()
        or not folder.is_dir()
        or {path.name for path in folder.iterdir() if path.suffix.lower() == ".json"}
        != {f"{slug}.json" for slug in entries}
    ):
        raise ValueError("Invalid model inventory")
    rows = []
    for slug, signature in entries.items():
        path = folder / f"{slug}.json"
        entry = _read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != signature:
            raise ValueError(f"Archive digest mismatch for {slug}")
        rows.append({"model": names[slug], **grade(packet, truth, entry)})
    rows.sort(key=lambda row: (-row["score"], row["model"]))
    baselines = []
    for name, answers in comparison.items():
        submission = {"packet_id": expected, "answers": answers}
        baselines.append({"model": name, **grade(packet, truth, submission)})
    result = {
        **({"version": version} if version >= 2 else {}),
        "packet_id": expected,
        "isolation": plan["isolation"],
        "n": len(truth),
        "models": rows,
        "controls": baselines,
        "unscored": {names[k]: v for k, v in missing.items()},
        "protocol_notes": {names[k]: v for k, v in notes.items()},
        "leave_one_organ_out": _stability(rows),
        "by_age": _age_split(rows + baselines, packet),
    }
    if version == 3:
        result["by_mechanism"] = _by_mechanism(rows + baselines, truth)
    return result


def _mechanism_table(result):
    groups = result["by_mechanism"]
    labels = [name.replace("_", " ").capitalize() for name in groups]
    lines = [
        "",
        "## Correct predictions by mechanism",
        "",
        "Each column groups cases by the true setting. A miss on an unchanged case means the model reported a change where there was none.",
        "",
        "| Model or control | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(groups),
    ]
    for row in result["models"] + result["controls"]:
        name = row["model"]
        counts = (f"{g['correct'][name]}/{g['n']}" for g in groups.values())
        lines.append(f"| {name} | " + " | ".join(counts) + " |")
    return lines


def markdown(result):
    n = result["n"]
    version = result.get("version", 1)
    spec = f"aging_recovery_v{version}.md" if version >= 2 else "aging_recovery.md"
    if version == 3:
        intro = (
            f"Each model saw the same 70 labeled examples and {n} held-out synthetic cases. "
            "Models chose among six mechanism changes and an unchanged setting, then estimated two outcomes five years after injury. "
            "They saw the initial state, differences from an uninjured peer after one and two years, and the injured tissue’s autophagy index at all three times. "
            "Scores belong to this round alone."
        )
    else:
        intro = (
            f"Each model saw the same 60 labeled examples and {n} held-out synthetic cases. "
            "The task was to infer the changed mechanism and estimate two tissue outcomes five years after injury using the first year of data."
        )
        if version == 2:
            intro += " The simulator includes immune workload and replicative stress. Only the pre-injury state and the one-year difference from a matched peer were provided. Scores belong to this round alone."
    lines = [
        "# Aging recovery leaderboard"
        + (f" · Round {version}" if version >= 2 else ""),
        "",
        intro,
        "",
        (
            "The score awards 40 points for the mechanism and up to 30 per numerical target. "
            "Error columns are mean absolute errors in percentage points. Lower is better. "
            "The outcomes refer to the functional deficit closed and the excess persistent senescent fraction relative to a matched uninjured run."
        ),
        "",
        "**Internal pilot.** " + result["isolation"],
        "",
        "| Rank | Model | Points / 100 | Mechanism | Recovery error | Persistent error |",
        "|---:|---|---:|---:|---:|---:|",
    ]

    def display(rank, row):
        return (
            f"| {rank} | {row['model']} | {row['score']:.2f} | {row['correct']}/{n} | "
            f"{row['recovery_mae_pp']:.3f} | {row['persistent_mae_pp']:.4f} |"
        )

    for row in result["models"]:
        rank = 1 + sum(other["score"] > row["score"] for other in result["models"])
        lines.append(display(rank, row))
    for row in result["controls"]:
        lines.append(display("Control", row))
    for name, note in result["protocol_notes"].items():
        lines.extend(["", f"**{name}** — {note}"])
    for name, reason in result["unscored"].items():
        lines.extend(["", f"{name} was unscored. {reason}"])
    if version == 3:
        lines.extend(_mechanism_table(result))
        lines.extend(["", "## Leaders after omitting one organ system", ""])
        lines.extend(["| Omitted system | Leader or tied leaders |", "|---|---|"])
        for system, trial in result["leave_one_organ_out"].items():
            lines.append(f"| {system} | {', '.join(trial['leaders'])} |")
    if result["models"]:
        first = result["models"][0]["model"]
        trials = list(result["leave_one_organ_out"].values())
        wins = sum(first in trial["leaders"] for trial in trials)
        lines.extend(
            [
                "",
                (
                    f"{first} led or tied in {wins} of {len(trials)} checks that each omitted one organ system. "
                    "These checks reuse cases. This single round cannot establish a durable ordering of models."
                ),
            ]
        )
    ages = result["by_age"]
    within, beyond = ages["through_max"], ages["above_max"]
    if within["n"] and beyond["n"]:
        cutoff = ages["max_train_age"]
        lines.extend(
            [
                "",
                "## Extrapolation to later ages",
                "",
                (
                    f"The oldest training example was {cutoff}. Of the hidden injuries, "
                    f"{within['n']} occurred by that age and {beyond['n']} occurred later. "
                    + (
                        "The age split was planned before testing. "
                        if version >= 2
                        else "This exploratory split was added after submissions began. "
                    )
                    + "The groups contain different organs and mechanisms. "
                    "These errors have no extra weight in the ranking."
                ),
                "",
                f"| Model or control | Recovery ≤{cutoff} | Recovery >{cutoff} | Persistent ≤{cutoff} | Persistent >{cutoff} |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, first_group in within["errors"].items():
            later = beyond["errors"][name]
            lines.append(
                f"| {name} | {first_group['recovery_mae_pp']:.3f} | {later['recovery_mae_pp']:.3f} | "
                f"{first_group['persistent_mae_pp']:.4f} | {later['persistent_mae_pp']:.4f} |"
            )
    lines.extend(
        [
            "",
            (
                "This pilot measures reconstruction of a simulator. It provides no evidence of human treatment effects. "
                "The cases are retired and the answers are public."
            ),
            "",
            (
                f"[Methods and limitations](../../spec/{spec}) · [Packet](packet.json) · "
                "[Raw responses](submissions/) · [Scores by case](results.json) · [Recorded settings](plan.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def command(args):
    from .aging_board_view import render

    result = replay(args.archive, regenerate=args.regenerate, workers=args.workers)
    text = markdown(result)
    if args.check and (
        result != _read(args.archive / "results.json")
        or text != (args.archive / "LEADERBOARD.md").read_text(encoding="utf-8")
    ):
        raise ValueError("Saved scores or leaderboard differ from replay")
    for path, content in (
        (args.json_out, json.dumps(result, indent=2, allow_nan=False) + "\n"),
        (args.md_out, text),
        (args.html, render(result) if args.html else None),
    ):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    print(text, end="")
    return 0
