"""Evaluator-owned round creation, frozen packets, one-shot live sessions and replay."""

from __future__ import annotations

import json
import os
import random
import secrets
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from . import FORMS, PROTOCOL, SUITES, catalog, engine_for
from .scoring import METRICS, assess, bounded, summarize, unit

LIVE = {"marathon", "blackbox"}


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def read(path, limit=64 << 20):
    if path.stat().st_size > limit:
        raise ValueError("Input exceeds size limit")
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        encode(obj)  # reject non-finite floats, including overflows
    except (RecursionError, UnicodeError, ValueError) as exc:
        raise ValueError("Invalid JSON, duplicate keys or nonfinite number") from exc
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def write(path, data):
    with path.open("xb") as out:
        out.write(encode(data) + b"\n")


def _restricted(value):
    if isinstance(value, dict):
        return bool(
            {"reference", "gold", "seed", "private", "solution", "answer_key"} & value.keys()
        ) or any(_restricted(v) for v in value.values())
    return isinstance(value, (tuple, list)) and any(_restricted(v) for v in value)


def make_case(slot, form, seed, stress=False):
    suite = slot["suite"]
    engine = engine_for(suite, stress)
    public, private = engine.make(suite, slot["index"], seed)
    if not {"prompt", "schema"} <= public.keys() or _restricted(public):
        raise ValueError(f"Invalid public case {slot['id']}")
    # Materialize JSON exactly as seen by an evaluator.
    pub, key = json.loads(encode([public, private]))
    return {
        **slot,
        "stress": stress,
        "form": form,
        "public": pub,
        "private": key,
        "metrics": sorted(METRICS[suite]),
    }


def generate(folder: Path, suites=None, indices=None, practice_seed=None, stress=False):
    slots = [
        s
        for s in catalog()
        if (suites is None or s["suite"] in suites) and (indices is None or s["index"] in indices)
    ]
    if not slots or (suites and set(suites) - SUITES.keys()):
        raise ValueError("Invalid or empty selection")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = folder / "private"
    public = folder / "public"
    private.mkdir(mode=0o700)
    public.mkdir()
    rng = secrets.SystemRandom() if practice_seed is None else random.Random(practice_seed)
    mode = "blind" if practice_seed is None else "practice"
    manifest = dict(
        stress=stress,
        protocol=PROTOCOL,
        mode=mode,
        tasks={},
        instructions=(
            "Return {packet_id: <id>, answers: {<task id>: {answer: <object per schema>, "
            "confidence: <probability of task pass from 0 to 1>}}}. For interactive tasks use "
            "the evaluator's JSONL session and submit its exact final answer. No external lookup."
        ),
    )
    keys = {}
    seen = set()
    for slot in slots:
        for form in FORMS:
            task = f"{slot['id']}-{form}"
            case = make_case(slot, form, rng.getrandbits(128), stress)
            pub = case["public"]
            checksum = digest(pub)
            if checksum in seen:
                raise ValueError(f"Duplicate public instance: {task}")
            seen.add(checksum)
            manifest["tasks"][task] = dict(
                suite=slot["suite"], tier=slot["tier"], interactive=slot["suite"] in LIVE, sha256=checksum
            )
            write(public / f"{task}.json", pub)
            write(private / f"{task}.json", case["private"])
            keys[task] = digest(case["private"])
    packet_id = digest(manifest)
    write(public / "manifest.json", {**manifest, "packet_id": packet_id})
    write(private / "index.json", dict(packet_id=packet_id, keys=keys))
    return {"packet_id": packet_id, "mode": mode, "instances": len(keys)}


def index(folder):
    manifest = read(folder / "public/manifest.json")
    idx = read(folder / "private/index.json")
    if (
        manifest.pop("packet_id") != idx["packet_id"]
        or digest(manifest) != idx["packet_id"]
        or manifest["protocol"] != PROTOCOL
        or manifest["tasks"].keys() != idx["keys"].keys()
    ):
        raise ValueError("Wrong protocol or changed manifest")
    return {**manifest, **idx}


def load_case(folder, plan, task):
    if task not in plan["tasks"]:
        raise ValueError("Unknown task")
    slot_id, form = task.rsplit("-", 1)
    slot = next((s for s in catalog() if s["id"] == slot_id), None)
    if not slot or form not in FORMS:
        raise ValueError("Invalid task ID")
    public = read(folder / "public" / f"{task}.json")
    private = read(folder / "private" / f"{task}.json")
    if digest(public) != plan["tasks"][task]["sha256"] or digest(private) != plan["keys"][task]:
        raise ValueError("Changed round contents")
    return {
        **slot,
        "stress": plan.get("stress", False),
        "form": form,
        "public": public,
        "private": private,
        "metrics": sorted(METRICS[slot["suite"]]),
    }


@contextmanager
def _round_lock(folder, *, grading):
    """Keep the receipt set stable while freezing and scoring, even across processes."""
    # An OS lock on the existing trusted index is released even on process death.
    # Windows serializes all sessions. POSIX permits concurrent readers.
    with (folder / "private/index.json").open("rb") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                mode = fcntl.LOCK_EX if grading else fcntl.LOCK_SH
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Round busy, finish active sessions or grading first") from exc
        yield


def read_receipt(path):
    """An absent or interrupted receipt never counts as evidence of completion."""
    try:
        return read(path, limit=1024)
    except (FileNotFoundError, ValueError):
        return {}


def play(folder, task, input_stream=sys.stdin, output_stream=sys.stdout):
    """Issue one transcript per round/task. Run on the host, piping only stdin/stdout."""
    with _round_lock(folder, grading=False):
        return _play(folder, task, input_stream, output_stream)


def _play(folder, task, input_stream, output_stream):
    plan = index(folder)
    case = load_case(folder, plan, task)
    suite = case["suite"]
    if suite not in LIVE:
        raise ValueError("Static task")
    if (folder / "private/graded.json").exists():
        raise ValueError("Round already graded")
    base = folder / "private" / task
    # Exclusive before the first observation. A dropped connection cannot reroll.
    try:
        base.with_suffix(".started").touch(exist_ok=False)
    except FileExistsError:
        raise ValueError("Live session already started") from None

    def save_receipt(answer):
        write(
            base.with_suffix(".receipt"), {"answer_sha256": digest(answer), "packet_id": plan["packet_id"]}
        )

    engine_for(suite, case["stress"]).play(
        case["public"], case["private"], input_stream, output_stream, on_final=save_receipt
    )


def preflight(public, submission):
    """Check only the public envelope. Never touch labels, sessions or the submission lock."""
    manifest = read(public / "manifest.json")
    packet_id = manifest.pop("packet_id")
    if digest(manifest) != packet_id or submission.get("packet_id") != packet_id:
        raise ValueError("Incorrect packet ID")
    tasks = manifest["tasks"]
    answers = submission.get("answers")
    if not isinstance(answers, dict) or answers.keys() - tasks.keys():
        raise ValueError("Expected answers keyed by issued task IDs")
    missing = sorted(tasks.keys() - answers.keys())
    invalid = sorted(
        k
        for k, v in answers.items()
        if not (
            isinstance(v, dict)
            and isinstance(v.get("answer"), dict)
            and v["answer"]
            and unit(v.get("confidence"))
            and bounded(v)
            and len(json.dumps(v)) <= 1_000_000
        )
    )
    return dict(
        ready=not missing and not invalid,
        packet_id=packet_id,
        expected=len(tasks),
        missing=missing,
        invalid_envelopes=invalid,
    )


def grade(folder, submission):
    with _round_lock(folder, grading=True):
        return _grade(folder, submission)


def _grade(folder, submission):
    plan = index(folder)
    answers = submission.get("answers")
    if (
        submission.get("packet_id") != plan["packet_id"]
        or not isinstance(answers, dict)
        or answers.keys() - plan["tasks"].keys()
    ):
        raise ValueError("Wrong packet ID, answer map or extra task IDs")
    fingerprint = digest(submission)
    if plan["mode"] == "blind":
        # Replaying the exact same file is safe. Different guesses can never
        # receive incremental feedback on a frozen packet.
        seal = folder / "private/graded.json"
        receipts = {p.stem: digest(read_receipt(p)) for p in (folder / "private").glob("*.receipt")}
        record = dict(packet_id=plan["packet_id"], submission_sha256=fingerprint, receipts=receipts)
        try:
            write(seal, record)
        except FileExistsError:
            frozen = read(seal)
            if frozen.get("receipts") != receipts:
                raise ValueError("Live receipts changed since grading")
            if frozen != record:
                raise ValueError("Blind submission already frozen") from None
    rows = []
    for task in plan["tasks"]:
        case = load_case(folder, plan, task)
        entry = answers.get(task)
        mismatch = False
        if case["suite"] in LIVE and entry is not None and plan["mode"] == "blind":
            receipt = folder / "private" / f"{task}.receipt"
            mismatch = (
                not receipt.is_file()
                or not isinstance(entry, dict)
                or read_receipt(receipt)
                != {"packet_id": plan["packet_id"], "answer_sha256": digest(entry.get("answer"))}
            )
        row = assess(case, None if mismatch else entry)
        if mismatch:
            row["status"] = "no_matching_receipt"
        rows.append(row)
    return dict(
        protocol=PROTOCOL,
        packet_id=plan["packet_id"],
        mode=plan["mode"],
        stress=plan.get("stress", False),
        submission_sha256=fingerprint,
        summary=summarize(rows, bootstrap=500, mode=plan["mode"]),
        rows=rows,
    )
