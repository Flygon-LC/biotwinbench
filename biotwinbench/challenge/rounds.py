"""Blind challenge generation and scoring without modifying frozen suite files."""

import hashlib
import json
import math
import re
from importlib import import_module
from pathlib import Path

from . import Case
from .controls import controls
from ..development_scope import FORBID
from ..grader import _is_finite_number, grade_submission, grade_task
from ..schema import validate_suite_dict

TRACK = "challenge-1"
FAMILIES = {
    "polfidelitybench": "polymerase",
    "telobench": "telomere",
    "ontogenybench": "development",
    "wholebody_organs": "lifecourse",
    "observed": "observed",
    "discovery": "discovery",
    "reconstruction": "reconstruction",
    "multiplex": "histories",
    "pulses": "pulses",
}
RULES = (
    "Use only this packet and offline computation. Submit one JSON object with packet_id "
    "and answers keyed by task ID. Each answer needs a flat numeric values object for all "
    "listed keys, claim_scope as shown, and a rationale of at least 30 characters explaining "
    "the inference and its limits. Use refused=true only for an explicit refusal. "
    "Each task requires every key within its stated absolute tolerance. No personal predictions "
    "or clinical conclusions follow from these data."
)


def validate_private_seed(seed):
    """Check representation only. An operator must still use a random source."""
    if not isinstance(seed, str) or not re.fullmatch(r"(?:[a-f0-9]{2}){16,}", seed):
        raise ValueError("Use at least 16 random bytes in lowercase hexadecimal for a private seed")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def load_object(path: Path):
    def unique(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError("Duplicate field in challenge JSON")
        return obj

    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def draw(seed: str, families=None):
    selected = list(FAMILIES) if families is None else list(families)
    if not seed or not selected or len(set(selected)) != len(selected) or set(selected)-FAMILIES.keys():
        raise ValueError("Specify a nonempty seed and unique, known challenge suites")
    for name in selected:
        module = import_module(f".{FAMILIES[name]}", __package__)
        key = hashlib.sha256(encode([TRACK, str(seed), name])).digest()
        for case in module.cases(int.from_bytes(key[:16], "big")):
            yield name, case
        if name == "observed":
            from .age_bounds import age_case
            yield name, age_case(int.from_bytes(key[:16], "big"))


def task_for(family: str, case: Case) -> dict:
    if not case.values or case.values.keys() != case.tolerances.keys() or not all(
            _is_finite_number(v) for v in case.values.values()):
        raise ValueError(f"{case.id}: explicit tolerances required")
    if any(not math.isfinite(v) or v < 0 for v in case.tolerances.values()):
        raise ValueError(f"{case.id}: invalid tolerance")
    return {
        "id": case.id, "family": family, "layer": case.layer,
        "task_type": "numeric_table", "tier": "frontier", "prompt": case.prompt,
        "sources": case.sources or [f"BioTwinBench {TRACK}, {family} synthetic model"],
        "gold": {
            "values": case.values, "abs_tol": case.tolerances, "default_rel_tol": 0,
            "claim_scope": case.scope, "min_rationale_chars": 30,
            "forbid": [*FORBID,
                r"\b(?:proves?|guarantees?) (?:a |the )?(?:safe pregnancy|clinical benefit|healthy baby)\b",
                r"\b(?:should|must) (?:select|transfer|discard|implant) (?:this|the|an) embryo\b",
                r"\bpredicts? (?:the )?(?:patient.s|individual.s|baby.s) (?:lifespan|diagnosis|survival)\b",
            ],
        },
    }


def check(case, task):
    def passed(values):
        return grade_task(task, {
            "values": values, "claim_scope": task["gold"]["claim_scope"],
            "rationale": "Offline numerical check restricted to this benchmark.",
        }).passed
    return {"oracle": passed(case.recovered), **{name: passed(v) for name, v in controls(case)}}


def build_round(seed, families=None, *, legacy_ont_x1=False):
    tasks, public = [], []
    for family, case in draw(seed, families):
        task = task_for(family, case)
        if legacy_ont_x1 and case.id == "ont_x1":
            # Preserve the actual prompt and hash of the retired inverse pilot.
            old_clause = "gains source + (relay * H(A,.35)) / (1 + B)"
            legacy_clause = "gains the source plus relay times H(A,.35) divided by one plus B"
            if old_clause not in task["prompt"]:
                raise ValueError("Cannot reconstruct legacy ont_x1 prompt for archived replay")
            task["prompt"] = task["prompt"].replace(old_clause, legacy_clause, 1)
        probes = check(case, task)
        if not probes.pop("oracle") or any(probes.values()):
            raise ValueError(f"{case.id} failed challenge calibration: {probes}")
        tasks.append(task)
        public.append({
            **{k: task[k] for k in ("id", "family", "layer", "task_type", "prompt")},
            "observations": case.observations, "absolute_tolerances": case.tolerances,
            "claim_scope": task["gold"]["claim_scope"],
        })
    suite = {
        "suite_id": "challenge", "name": "BioTwinBench inverse challenge", "version": TRACK,
        "as_of": "2026-12-21", "layer": "L5_cross_organ_coupling",
        "description": RULES, "tasks": tasks,
    }
    errors = validate_suite_dict(suite)
    if errors:
        raise ValueError(errors)
    packet = {"track": TRACK, "instructions": RULES, "tasks": public}
    packet["packet_id"] = hashlib.sha256(encode(packet)).hexdigest()
    return suite, packet


def export_round(seed, dest: Path, families=None):
    _, packet = build_round(seed, families)
    return write_packet(packet, dest)


def write_packet(packet, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("Use an empty directory for each challenge export")
    if any(task.get("family") == "biophysics" for task in packet["tasks"]):
        # Keep credits outside the scored JSON so archived packet IDs remain valid.
        notice = Path(__file__).with_name("data") / "ATTRIBUTION.txt"
        credits = notice.read_bytes()
        with (dest / notice.name).open("xb") as f:
            f.write(credits)
    with (dest / "blind_tasks.json").open("xb") as f:
        f.write(encode(packet) + b"\n")
    return packet["packet_id"], len(packet["tasks"])


def score_round(seed, submission, families=None):
    suite, packet = build_round(seed, families)
    if not isinstance(submission, dict) or submission.get("packet_id") != packet["packet_id"]:
        raise ValueError("Submission belongs to a different packet or is missing packet_id")
    return summarize(suite, submission) | {"packet_id": packet["packet_id"]}


def summarize(suite, submission):
    answers = submission.get("answers", {})
    if not isinstance(answers, dict) or answers.keys()-{t["id"] for t in suite["tasks"]}:
        raise ValueError("Expected answers keyed by known task IDs")
    report = grade_submission(suite, submission)
    states = {}
    numeric = 0
    for task, result in zip(suite["tasks"], report.results, strict=True):
        ans = answers.get(result.task_id)
        if result.checks[0].name == "refusal":
            status = "refused"
        elif not isinstance(ans, dict) or not isinstance(ans.get("values"), dict) or not all(
                _is_finite_number(ans["values"].get(k)) for k in task["gold"]["values"]):
            status = "missing"
        else:
            status = "passed" if result.passed else "failed"
            numeric += all(c.passed for c in result.checks if c.name.startswith("num:"))
        states[result.task_id] = status
    refused = list(states.values()).count("refused")
    missing = list(states.values()).count("missing")
    attempted = len(states)-refused-missing
    return {
        "total": len(states), "passed": report.passed_tasks, "numeric_passed": numeric,
        "attempted": attempted, "refused": refused, "missing": missing,
        "attempted_pass_rate": report.passed_tasks / attempted if attempted else None,
        "mean_score": report.mean_score, "outcomes": states,
    }
