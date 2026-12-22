"""Evaluate a predeclared model panel without treating abstentions as evidence of difficulty."""

import argparse
import json
import re
import secrets
from pathlib import Path
from statistics import fmean, pstdev

from ..grader import _is_finite_number
from .rounds import FAMILIES, build_round, load_object, summarize, validate_private_seed, write_packet


def _key(suite):
    return {t["id"]: t["gold"] for t in suite["tasks"]}


def _restore_key(suite, key, index):
    """Allow harmless float drift, but always grade against the original key."""
    live = _key(suite)
    if not isinstance(key, dict) or key.keys() != live.keys():
        raise ValueError(f"Invalid grading key on draw {index}")
    for tid, current in live.items():
        saved = key[tid]
        if "values" not in current:
            if saved != current:
                raise ValueError(f"Cannot reproduce grading key for {tid} on draw {index}")
            continue
        values = saved.get("values") if isinstance(saved, dict) else None
        if (not isinstance(values, dict) or values.keys() != current["values"].keys()
                or saved != {**current, "values": values}
                or any(not _is_finite_number(v)
                       or abs(v - current["values"][k]) > current["abs_tol"][k] / 100
                       for k, v in values.items())):
            raise ValueError(f"Cannot reproduce grading key for {tid} on draw {index}")
        current["values"] = values


def _validate(plan):
    models = plan.get("models")
    seeds = plan.get("seeds")
    if (not isinstance(models, list) or len(models) < 2 or not all(
            isinstance(m, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,80}", m) for m in models)
            or len(set(models)) != len(models)):
        raise ValueError("Declare at least two distinct model IDs")
    if (not isinstance(seeds, list) or len(seeds) < 5 or not all(isinstance(s, str) and s.strip() for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Declare at least five distinct nonempty seed strings")

    for seed in seeds:
        validate_private_seed(seed)
    families = plan.get("suites", list(FAMILIES))
    if not isinstance(families, list) or not families or not all(
            isinstance(x, str) and x in FAMILIES for x in families) or len(set(families)) != len(families):
        raise ValueError("Declare distinct, known suites")
    return models, seeds, families


def prepare(directory, models, families, draws=5, *, public_dir=None):
    """Create an operator-only plan and solver packets. Never reuse a destination."""
    if not 5 <= draws <= 10:
        raise ValueError("Prepare between 5 and 10 draws")
    plan = dict(models=models, suites=families, seeds=[secrets.token_hex(24) for _ in range(draws)])
    _validate(plan)
    if directory.exists():
        raise FileExistsError(directory)
    if public_dir is not None:
        private = directory.resolve()
        public = public_dir.resolve()
        if public.is_relative_to(private) or private.is_relative_to(public):
            raise ValueError("Operator and public directories must be separate")
        if public_dir.exists():
            raise FileExistsError(public_dir)
        if not public_dir.parent.is_dir():
            raise FileNotFoundError(public_dir.parent)
    # A calibration failure must not leave an apparently ready, partial panel.
    rounds = [build_round(seed, families) for seed in plan["seeds"]]
    ready = [packet for _, packet in rounds]
    plan["packets"] = [p["packet_id"] for p in ready]
    plan["grading_keys"] = [_key(suite) for suite, _ in rounds]
    if len(set(plan["packets"])) != draws:
        raise ValueError("Repeated packet")
    directory.mkdir(mode=0o700)
    packets = public_dir if public_dir is not None else directory / "packets"
    packets.mkdir(mode=0o700)
    (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return [write_packet(packet, packets / str(i))[0] for i, packet in enumerate(ready)]


def evaluate(directory):
    """Grade one directory of submissions per model. Require all packets to match the plan."""
    plan = load_object(directory / "plan.json")
    models, seeds, families = _validate(plan)
    if "packets" in plan and (not isinstance(plan["packets"], list) or len(plan["packets"]) != len(seeds)):
        raise ValueError("Expected one packet ID per draw")
    if "grading_keys" in plan and (not isinstance(plan["grading_keys"], list)
                                   or len(plan["grading_keys"]) != len(seeds)):
        raise ValueError("Expected one grading key per draw")
    marker = directory / "legacy.json"
    legacy = marker.exists()
    if legacy and (load_object(marker) != {"prompt": "ont_x1-v1"} or "ontogenybench" not in families):
        raise ValueError("Unknown archived prompt revision")
    deviations = directory / "exclusions.json"
    exclusions = load_object(deviations) if deviations.exists() else {}
    if exclusions.keys() - set(models) or not all(
            isinstance(reason, str) and reason.strip() for reason in exclusions.values()):
        raise ValueError("Exclusions require a declared model and a reason")
    records = {model: [] for model in models}
    packets = []
    inventory = None
    for i, seed in enumerate(seeds):
        if legacy:
            suite, packet = build_round(seed, families, legacy_ont_x1=True)
        else:
            suite, packet = build_round(seed, families)
        pid = packet["packet_id"]
        if "packets" in plan and plan["packets"][i] != pid:
            raise ValueError(f"Cannot reproduce packet for draw {i}. Check generator revision and plan.")
        if "grading_keys" in plan:
            _restore_key(suite, plan["grading_keys"][i], i)
        ids = {t["id"] for t in suite["tasks"]}
        if not ids or len(ids) != len(suite["tasks"]) or (inventory is not None and ids != inventory):
            raise ValueError(f"Inconsistent task inventory on draw {i}")
        inventory = ids
        if pid in packets:
            raise ValueError("Repeated packet")
        packets.append(pid)
        for model, reports in records.items():
            path = directory / model / f"{i}.json"
            try:
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    reports.append({"status": "invalid", "reason": "submission"})
                    continue
                sub = load_object(path)
                if sub.get("packet_id") != pid:
                    reports.append({"status": "invalid", "reason": "packet_id"})
                    continue
                reports.append(summarize(suite, sub))
            except FileNotFoundError:
                reports.append({"status": "absent"})
            except (ValueError, RecursionError, OSError):
                # Preserve the original submission. Invalid input never counts as
                # a score, and need not prevent evaluation of the other models.
                reports.append({"status": "invalid", "reason": "submission"})

    results = {}
    for model, reports in records.items():
        attempted = sum(r.get("attempted", 0) for r in reports)
        total = len(seeds)*len(inventory)
        passed = sum(r.get("passed", 0) for r in reports)
        numeric = sum(r.get("numeric_passed", 0) for r in reports)
        complete = attempted == total
        rates = [r["attempted_pass_rate"] for r in reports if r.get("attempted")]
        # Keep the exact decision separate from rounding and partial-credit scores.
        above = any(4*r.get("numeric_passed", 0) > len(inventory) for r in reports)
        results[model] = {
            "passed": passed, "numeric_passed": numeric, "total": total, "attempted": attempted,
            "refused": sum(r.get("refused", 0) for r in reports),
            "attempted_pass_rate": passed/attempted if attempted else None,
            "pass_rate_sd": pstdev(rates) if complete else None,
            "mean_score": fmean(r["mean_score"] for r in reports) if complete else None,
            "target": "exceeded" if above else "within" if complete else "incomplete",
            "draws": reports,
        }
        # Never erase submissions or silently shrink the predeclared panel.
        if model in exclusions:
            results[model]["exclusion_reason"] = exclusions[model]
    return {
        "suites": families, "packets": packets, "models": results,
        "panel_within_25_percent": not exclusions and all(m["target"] == "within" for m in results.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Create a fresh operator-only round")
    parser.add_argument("--public-dir", type=Path, help="Separate fresh directory for packet files only")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--suites", nargs="+", choices=list(FAMILIES))
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.directory, args.models, args.suites or list(FAMILIES),
                                 args.draws if args.draws is not None else 5, public_dir=args.public_dir)))
        return 0
    if args.models or args.suites or args.draws is not None or args.public_dir is not None:
        parser.error("Set the plan only at preparation time")
    report = evaluate(args.directory)
    print(json.dumps(report, indent=2))
    return 0 if report["panel_within_25_percent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
