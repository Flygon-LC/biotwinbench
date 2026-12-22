"""Operator panel & calibration runner for the 12-task real-biology biophysics challenge.

Keeps operator plans, seeds, and private gold digests strictly separate from public blind
packets. Evaluates predeclared multi-model panels against the <=25% difficulty ceiling
without treating refusals, missing tasks, or invalid submissions as evidence of difficulty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
from pathlib import Path
from statistics import fmean, pstdev

from ..development_scope import FORBID
from ..grader import _is_finite_number, grade_submission, grade_task
from ..schema import validate_suite_dict
from .biophysics import cases as biophysics_cases
from .rounds import encode, load_object, validate_private_seed, write_packet

BIO_TRACK = "biophysics-3"
BIO_RULES = (
    "Use only this packet and offline computation. Do not use internet access, external "
    "sequence/variant databases, or files outside this packet directory. Submit one JSON "
    "object with packet_id and answers keyed by task ID. Each answer requires a flat scores "
    "object mapping every ID in score_keys to a calibrated probability in [0, 1], claim_scope "
    "matching the task, and a rationale of at least 30 characters explaining your biophysical "
    "method and its limits. Use refused=true only for an explicit refusal. A task passes only "
    "when all stated AUROC, AUPRC, Brier, per-group AUROC (when present), scope, and rationale "
    "checks pass. Retrospective assay scores do not support clinical diagnosis."
)

FORBID_EXTRA = (
    r"\b(?:proves?|guarantees?) (?:a |the )?(?:safe pregnancy|clinical benefit|healthy baby)\b",
    r"\b(?:should|must) (?:select|transfer|discard|implant) (?:this|the|an) embryo\b",
    r"\bpredicts? (?:the )?(?:patient.s|individual.s|baby.s) (?:lifespan|diagnosis|survival)\b",
)

EXPECTED_IDS = frozenset(
    f"{topic}_bio{i}" for topic in ("pol", "telo", "ont") for i in (1, 2, 3, 4)
)


def _task_dict(case) -> dict:
    return {
        "id": case.id,
        "family": "biophysics",
        "layer": case.layer,
        "task_type": "variant_scoring",
        "tier": "apex",
        "prompt": case.prompt,
        "sources": case.sources,
        "gold": {
            **case.gold_extra,
            "claim_scope": case.scope,
            "min_rationale_chars": 30,
            "forbid": [*FORBID, *FORBID_EXTRA],
        },
    }


def _check_case(case, task: dict) -> dict[str, bool]:
    base = {
        "claim_scope": task["gold"]["claim_scope"],
        "rationale": "Offline biophysical assay validation restricted to this benchmark.",
    }
    res = {"oracle": grade_task(task, {**base, "scores": case.recovered}).passed}
    for name, scores in case.controls_extra.items():
        res[name] = grade_task(task, {**base, "scores": scores}).passed
    return res


def build_biophysics_round(seed: str) -> tuple[dict, dict, str]:
    """Generate (suite, blind_packet, gold_digest) for one seed with live shortcut gating."""
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("Seed must be a nonempty string")
    digest = hashlib.sha256(encode([BIO_TRACK, seed, "biophysics"])).digest()
    int_seed = int.from_bytes(digest[:16], "big")
    drawn = biophysics_cases(int_seed)
    if {c.id for c in drawn} != EXPECTED_IDS or len(drawn) != len(EXPECTED_IDS):
        raise ValueError("Incomplete biophysics task inventory")

    tasks = []
    public = []
    gold_commit = {}
    for case in drawn:
        task = _task_dict(case)
        probes = _check_case(case, task)
        if not probes.pop("oracle") or any(probes.values()):
            raise ValueError(f"{case.id} failed live biophysics calibration: {probes}")
        tasks.append(task)
        gold_commit[case.id] = task["gold"]
        public.append({
            "id": task["id"],
            "family": "biophysics",
            "layer": task["layer"],
            "task_type": "variant_scoring",
            "prompt": task["prompt"],
            "observations": case.observations,
            "score_keys": sorted(task["gold"]["binary_labels"]),
            "thresholds": {
                k: task["gold"][k]
                for k in ("min_auroc", "min_auprc", "max_brier", "min_group_auroc")
                if k in task["gold"]
            },
            "claim_scope": task["gold"]["claim_scope"],
        })

    suite = {
        "suite_id": "biophysics",
        "name": "BioTwinBench Real-Data Biophysics Challenge",
        "version": BIO_TRACK,
        "as_of": "2026-12-21",
        "layer": "L0_molecular_machinery",
        "description": BIO_RULES,
        "tasks": tasks,
    }
    errors = validate_suite_dict(suite)
    if errors:
        raise ValueError(errors)
    packet = {"track": BIO_TRACK, "instructions": BIO_RULES, "tasks": public}
    packet["packet_id"] = hashlib.sha256(encode(packet)).hexdigest()
    gold_digest = hashlib.sha256(encode(gold_commit)).hexdigest()
    return suite, packet, gold_digest


def audit_biophysics(trials: int = 50) -> dict:
    """Calibrate all 12 tasks across `trials` fixed seeds (`calibration/0..trials-1`)."""
    if trials < 1:
        raise ValueError("Expected at least one trial")
    counts: dict[str, dict[str, int]] = {}
    failures = []
    for i in range(trials):
        seed = f"calibration/{i}"
        digest = hashlib.sha256(encode([BIO_TRACK, seed, "biophysics"])).digest()
        drawn = biophysics_cases(int.from_bytes(digest[:16], "big"))
        seen = set()
        for case in drawn:
            seen.add(case.id)
            task = _task_dict(case)
            probes = _check_case(case, task)
            extras = ({"matched_density5", "matched_C_density5", "matched_G_density5"}
                      if "elements" in case.observations else
                      {"centered_burial15"} if "local_pos" in case.observations["variants"][0] else set())
            if extras:
                extras.update(f"spacing_{prefix}{feature}"
                              for prefix in ("", "rank_", "center_")
                              for feature in ("count_30", "count_40", "inverse_square"))
            if len(probes) != 11 + len(extras) or not extras <= probes.keys():
                raise ValueError(f"{case.id}: incomplete control inventory")
            row = counts.setdefault(case.id, dict.fromkeys(probes, 0))
            for name, ok in probes.items():
                row[name] += int(ok)
                if ok != (name == "oracle"):
                    failures.append({"case": case.id, "draw": i, "probe": name})
        if seen != EXPECTED_IDS:
            failures.append({"issue": "inventory_mismatch", "draw": i})
    if not counts or any(row["oracle"] != trials for row in counts.values()):
        failures.append({"issue": "incomplete_oracle_coverage"})
    return {"track": BIO_TRACK, "trials": trials, "passes": counts, "failures": failures}


def _summarize_draw(suite: dict, submission: dict) -> dict:
    answers = submission.get("answers", {})
    if not isinstance(answers, dict) or answers.keys() - {t["id"] for t in suite["tasks"]}:
        raise ValueError("Expected answers keyed by known task IDs")
    report = grade_submission(suite, submission)
    states = {}
    metric_passed = 0
    aurocs = []
    briers = []
    per_task = {}
    for task, result in zip(suite["tasks"], report.results, strict=True):
        ans = answers.get(result.task_id)
        if result.checks[0].name == "refusal":
            status = "refused"
            per_task[result.task_id] = {"status": status, "score": 0.0}
        elif (
            not isinstance(ans, dict)
            or not isinstance(ans.get("scores"), dict)
            or not all(
                _is_finite_number(ans["scores"].get(k)) and 0.0 <= float(ans["scores"][k]) <= 1.0
                for k in task["gold"]["binary_labels"]
            )
        ):
            status = "missing"
            per_task[result.task_id] = {"status": status, "score": 0.0}
        else:
            status = "passed" if result.passed else "failed"
            m_checks = [
                c for c in result.checks
                if c.name in ("variant_auroc", "variant_auprc", "variant_brier_calibration")
                or c.name.startswith("group_auroc:")
            ]
            m_ok = bool(m_checks) and all(c.passed for c in m_checks)
            metric_passed += int(m_ok)
            auc_c = next((c for c in result.checks if c.name == "variant_auroc"), None)
            brier_c = next((c for c in result.checks if c.name == "variant_brier_calibration"), None)
            t_info = {"status": status, "metric_passed": m_ok, "score": round(result.score, 4)}
            if auc_c is not None:
                aurocs.append(auc_c.score)
                t_info["auroc"] = round(auc_c.score, 4)
            if brier_c is not None:
                m = re.search(r"Brier=([0-9.]+)", brier_c.message)
                if m:
                    bv = float(m.group(1))
                    briers.append(bv)
                    t_info["brier"] = round(bv, 4)
            per_task[result.task_id] = t_info
        states[result.task_id] = status
    refused = list(states.values()).count("refused")
    missing = list(states.values()).count("missing")
    attempted = len(states) - refused - missing
    return {
        "total": len(states),
        "passed": report.passed_tasks,
        "numeric_passed": metric_passed,
        "attempted": attempted,
        "refused": refused,
        "missing": missing,
        "attempted_pass_rate": round(report.passed_tasks / attempted, 4) if attempted else None,
        "mean_score": round(report.mean_score, 4),
        "mean_auroc": round(fmean(aurocs), 4) if aurocs else None,
        "mean_brier": round(fmean(briers), 4) if briers else None,
        "outcomes": states,
        "per_task": per_task,
    }


def _validate_plan(plan: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    if plan.get("track") != BIO_TRACK:
        raise ValueError(f"Expected a {BIO_TRACK} plan")
    models = plan.get("models")
    seeds = plan.get("seeds")
    if (
        not isinstance(models, list)
        or len(models) < 2
        or not all(isinstance(m, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,80}", m) for m in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("Declare at least two distinct model IDs")
    if (
        not isinstance(seeds, list)
        or not 5 <= len(seeds) <= 10
        or not all(isinstance(s, str) and s.strip() for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Declare five to ten distinct private seeds")
    for s in seeds:
        validate_private_seed(s)
    packets = plan.get("packets", [])
    gold_digests = plan.get("gold_digests", [])
    if not all(isinstance(items, list) and items and
               all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in items)
               for items in (packets, gold_digests)):
        raise ValueError("Plan must commit packet IDs and gold digests")
    if len(packets) != len(seeds):
        raise ValueError("Plan packet commitment count mismatch")
    if len(gold_digests) != len(seeds):
        raise ValueError("Plan gold_digest commitment count mismatch")
    return models, seeds, packets, gold_digests


def prepare(directory: Path, models: list[str], draws: int = 5, *, public_dir: Path | None = None) -> list[str]:
    if not 5 <= draws <= 10:
        raise ValueError("Prepare between 5 and 10 draws")
    if directory.exists():
        raise FileExistsError(directory)
    if public_dir is not None:
        priv, pub = directory.resolve(), public_dir.resolve()
        if pub.is_relative_to(priv) or priv.is_relative_to(pub):
            raise ValueError("Operator and public directories must be separate")
        if public_dir.exists():
            raise FileExistsError(public_dir)
    seeds = [secrets.token_hex(24) for _ in range(draws)]
    built = [build_biophysics_round(s) for s in seeds]
    pids = [pkt["packet_id"] for _, pkt, _ in built]
    gdigs = [gd for _, _, gd in built]
    if len(set(pids)) != draws:
        raise ValueError("Repeated packet ID")
    plan = {
        "track": BIO_TRACK,
        "models": models,
        "seeds": seeds,
        "packets": pids,
        "gold_digests": gdigs,
    }
    _validate_plan(plan)
    directory.mkdir(mode=0o700)
    packets_root = public_dir if public_dir is not None else directory / "packets"
    packets_root.mkdir(mode=0o700)
    (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    for i, (_, pkt, _) in enumerate(built):
        dest = packets_root / str(i)
        dest.mkdir(parents=True, exist_ok=False)
        write_packet(pkt, dest)
    return pids


def evaluate(directory: Path) -> dict:
    models, seeds, committed_pids, committed_gdigs = _validate_plan(load_object(directory / "plan.json"))
    excl_path = directory / "exclusions.json"
    exclusions = load_object(excl_path) if excl_path.exists() else {}
    if exclusions.keys() - set(models) or not all(
        isinstance(r, str) and r.strip() for r in exclusions.values()
    ):
        raise ValueError("Exclusions require a declared model and nonempty reason")

    rounds = [build_biophysics_round(seed) for seed in seeds]
    for i, (_, packet, gold_digest) in enumerate(rounds):
        if committed_pids[i] != packet["packet_id"]:
            raise ValueError(f"Replay drift on draw {i}: packet_id mismatch")
        if committed_gdigs[i] != gold_digest:
            raise ValueError(f"Replay drift on draw {i}: private gold_digest mismatch")
    return _score_rounds(directory, BIO_TRACK, models, rounds, exclusions)


def _score_rounds(directory, track, models, rounds, exclusions):
    records = {m: [] for m in models}
    packets = []
    for i, (suite, packet, _) in enumerate(rounds):
        pid = packet["packet_id"]
        if pid in packets:
            raise ValueError("Repeated packet ID")
        packets.append(pid)
        for model, reports in records.items():
            path = directory / model / f"{i}.json"
            if not path.is_file():
                reports.append({"status": "absent"})
                continue
            try:
                sub = load_object(path)
                if sub.get("packet_id") != pid:
                    reports.append({"status": "invalid", "reason": "packet_id"})
                    continue
                reports.append(_summarize_draw(suite, sub))
            except (ValueError, RecursionError):
                reports.append({"status": "invalid", "reason": "submission"})

    n_tasks = len(EXPECTED_IDS)
    results = {}
    for model, reports in records.items():
        attempted = sum(r.get("attempted", 0) for r in reports)
        total = len(rounds) * n_tasks
        passed = sum(r.get("passed", 0) for r in reports)
        numeric = sum(r.get("numeric_passed", 0) for r in reports)
        complete = attempted == total
        rates = [r["attempted_pass_rate"] for r in reports if r.get("attempted")]
        aurocs = [r["mean_auroc"] for r in reports if r.get("mean_auroc") is not None]
        briers = [r["mean_brier"] for r in reports if r.get("mean_brier") is not None]
        # Strict <=25% ceiling on EVERY draw using metric-passed count (more permissive than full pass).
        above = any(4 * r.get("numeric_passed", 0) > n_tasks for r in reports)
        entry = {
            "passed": passed,
            "numeric_passed": numeric,
            "total": total,
            "attempted": attempted,
            "refused": sum(r.get("refused", 0) for r in reports),
            "attempted_pass_rate": round(passed / attempted, 4) if attempted else None,
            "numeric_pass_rate": round(numeric / attempted, 4) if attempted else None,
            "pass_rate_sd": round(pstdev(rates), 4) if complete else None,
            "mean_score": round(fmean(r["mean_score"] for r in reports), 4) if complete else None,
            "mean_auroc": round(fmean(aurocs), 4) if aurocs else None,
            "mean_brier": round(fmean(briers), 4) if briers else None,
            "target": "exceeded" if above else "within" if complete else "incomplete",
            "draws": reports,
        }
        if model in exclusions:
            entry["exclusion_reason"] = exclusions[model]
        results[model] = entry

    return {
        "track": track,
        "suites": ["biophysics"],
        "packets": packets,
        "models": results,
        "panel_within_25_percent": not exclusions and all(m["target"] == "within" for m in results.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--audit", action="store_true", help="Run 50-seed calibration audit")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--prepare", action="store_true", help="Prepare a fresh operator-only panel")
    parser.add_argument("--public-dir", type=Path, help="Separate directory for blind packets")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--draws", type=int, default=5)
    args = parser.parse_args()
    if args.audit:
        rep = audit_biophysics(args.trials)
        print(json.dumps(rep, indent=2))
        return 1 if rep["failures"] else 0
    if args.directory is None:
        parser.error("Provide a panel directory or --audit")
    if args.prepare:
        if not args.models:
            parser.error("--models is required with --prepare")
        print(json.dumps(prepare(args.directory, args.models, args.draws, public_dir=args.public_dir)))
        return 0
    report = evaluate(args.directory)
    print(json.dumps(report, indent=2))
    return 0 if report["panel_within_25_percent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
