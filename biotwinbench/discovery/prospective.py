"""Preregister binary aggregate forecasts and audit one locally frozen submission.

Receipts detect accidental changes. Independent custody/timestamping is still required
to establish precedence, prevent replacement and verify outcome provenance.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from statistics import fmean

from .rounds import digest, read, write

PROTOCOL = "prospective-1"
STAGES = ("register", "freeze", "resolve")


def _now():
    return datetime.now(UTC)


def _time(value):
    _require(isinstance(value, str), "Timestamp must be an ISO 8601 string with a time zone")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Missing timestamp time zone")
    return parsed.astimezone(UTC)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(obj, *keys):
    _require(isinstance(obj, dict) and set(obj) == set(keys), "Incorrect record fields")


def _id(value):
    _require(
        isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", value),
        "Use short nonpersonal identifiers",
    )


def _probability(p):
    return type(p) in (int, float) and 0 <= p <= 1


def _validate(stage, body, at, log):
    shared = ("protocol", "round_id")
    if stage == "register":
        _fields(body, *shared, "cutoff", "release_after", "source_id", "questions")
        _require(body["protocol"] == PROTOCOL, "Unsupported prospective protocol")
        _id(body["round_id"])
        _id(body["source_id"])
        _require(at < _time(body["cutoff"]) < _time(body["release_after"]), "Invalid registration window")
        qs = body["questions"]
        _require(isinstance(qs, dict) and qs, "No questions")
        for identifier, item in qs.items():
            _id(identifier)
            _fields(item, "question", "baseline")
            _require(isinstance(item["question"], str) and item["question"].strip(), "Blank question")
            _require(_probability(item["baseline"]), "Invalid baseline probability")
        return
    reg = log[0]["body"]
    if stage == "freeze":
        _fields(body, *shared, "registration", "forecaster", "probabilities")
        _id(body["forecaster"])
        _require(body["registration"] == log[0]["receipt"], "Wrong registration receipt")
        _require(at < _time(reg["cutoff"]), "Prediction window closed")
        values = body["probabilities"]
    else:
        _fields(body, *shared, "freeze", "source_id", "as_of", "outcomes")
        _require(body["freeze"] == log[1]["receipt"], "Wrong forecast receipt")
        _require(body["source_id"] == reg["source_id"], "Outcome source mismatch")
        _require(_time(reg["release_after"]) <= _time(body["as_of"]) <= at, "Invalid outcome date")
        values = body["outcomes"]
    _require(all(body[k] == reg[k] for k in shared), "Wrong round or protocol")
    _require(isinstance(values, dict) and values.keys() <= reg["questions"].keys(), "Unknown question ID")
    for value in values.values():
        if value is None:
            continue
        if stage == "freeze":
            _require(_probability(value), "Invalid prediction")
        else:
            _require(type(value) is int and value in (0, 1), "Binary aggregate outcomes must be 0 or 1")


def _scores(log):
    questions = log[0]["body"]["questions"]
    prediction = log[1]["body"]["probabilities"]
    observed = log[2]["body"]["outcomes"]
    missing_predictions = sorted(k for k in questions if prediction.get(k) is None)
    missing_outcomes = sorted(k for k in questions if observed.get(k) is None)
    matched = [
        k for k in sorted(questions) if prediction.get(k) is not None and observed.get(k) is not None
    ]
    n = len(questions)
    report = {
        "registered": n,
        "paired": len(matched),
        "paired_coverage": len(matched) / n,
        "prediction_coverage": (n - len(missing_predictions)) / n,
        "outcome_coverage": (n - len(missing_outcomes)) / n,
        "missing_predictions": missing_predictions,
        "missing_outcomes": missing_outcomes,
        "full_panel_brier": None,
        "paired_metrics": None,
    }
    if not matched:
        return report
    values = [(prediction[k], questions[k]["baseline"], observed[k]) for k in matched]
    brier = fmean((p - y) ** 2 for p, b, y in values)
    base = fmean((b - y) ** 2 for p, b, y in values)
    bins = []
    for i in range(5):
        group = [(p, y) for p, b, y in values if min(4, int(p * 5)) == i]
        if group:
            bins.append(
                {
                    "bin": i,
                    "n": len(group),
                    "mean_probability": fmean(p for p, y in group),
                    "event_frequency": fmean(y for p, y in group),
                }
            )
    report["paired_metrics"] = {
        "brier": brier,
        "baseline_brier": base,
        "brier_improvement": base - brier,
        "skill": 1 - brier / base if base > 0 and isfinite(brier / base) else None,
        "accuracy": fmean((p >= 0.5) == y for p, b, y in values),
        "baseline_accuracy": fmean((b >= 0.5) == y for p, b, y in values),
        "agreement_with_baseline": fmean((b >= 0.5) == (p >= 0.5) for p, b, y in values),
        "reliability": bins,
    }
    if len(matched) == n:
        report["full_panel_brier"] = brier
    return report


def _load(folder):
    log = []
    for i, stage in enumerate(STAGES):
        path = folder / f"{stage}.json"
        if not path.exists():
            continue
        _require(len(log) == i, "Gap in receipt sequence")
        record = read(path)
        _fields(record, "stage", "recorded_at", "body", "receipt")
        payload = {k: v for k, v in record.items() if k != "receipt"}
        _require(record["stage"] == stage and digest(payload) == record["receipt"], "Receipt mismatch")
        at = _time(record["recorded_at"])
        _require(
            at <= _now() and (not log or at >= _time(log[-1]["recorded_at"])),
            "Inconsistent local timestamps",
        )
        _validate(stage, record["body"], at, log)
        log.append(record)
    return log


def verify(folder: Path, witness: str | None = None):
    """Recheck the full sequence and optionally compare an externally stored receipt."""
    log = _load(folder)
    _require(log, "No registered round")
    if witness is not None:
        _require(any(r["receipt"] == witness for r in log), "Witness receipt absent")
    latest = log[-1]
    result = {
        "protocol": PROTOCOL,
        "round_id": latest["body"]["round_id"],
        "stage": latest["stage"],
        "recorded_at": latest["recorded_at"],
        "receipt": latest["receipt"],
    }
    if latest["stage"] == "resolve":
        result["scores"] = _scores(log)
    return result


def append(folder: Path, stage: str, body: dict):
    """Write each stage once. Never accept a caller-supplied recording time."""
    log = _load(folder)
    _require(len(log) < len(STAGES) and stage == STAGES[len(log)], "Unexpected or repeated stage")
    at = _now()
    _require(not log or at >= _time(log[-1]["recorded_at"]), "Clock moved backwards")
    _validate(stage, body, at, log)
    record = {"stage": stage, "recorded_at": at.isoformat(), "body": body}
    if stage == "register":
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(folder / f"{stage}.json", {**record, "receipt": digest(record)})
    return verify(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for step in (*STAGES, "verify"):
        cmd = commands.add_parser(step)
        cmd.add_argument("folder", type=Path)
        if step == "verify":
            cmd.add_argument("--witness", help="Previously published registration or freeze receipt")
        else:
            cmd.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            result = verify(args.folder, args.witness)
        else:
            result = append(args.folder, args.action, read(args.input))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
