"""Verify and summarize a retired inquiry pilot from plan.json and action logs.

Each planned model/draw gets a fresh simulator. An absent file is missing, a
run-only log is incomplete, and a final submission can pass or fail. A result
that disagrees with replay invalidates the archive, regardless of the score.
Log only accepted actions. Keep rejected requests in a separate operator log.
If no action was accepted, omit the transcript and report the episode as missing.
The optional sha256 map pins the inventory and raw bytes to a trusted plan.
From inquiry-3 onward each draw lists the checks that failed during replay. A null
failed_checks means the grader did not evaluate checks for that draw.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .active import _object
from .inquiry import Inquiry
from .rounds import encode, load_object

_STATUSES = ("missing", "incomplete", "failed", "passed")


def _read_plan(directory):
    path = directory / "plan.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular plan.json file")
    plan = load_object(path)
    if "packet_revision" in plan and (
        plan.get("track") not in ("inquiry-2", "inquiry-5") or plan["packet_revision"] != "pilot"
    ):
        raise ValueError("Unsupported packet revision")
    if set(plan) - {"sha256", "packet_revision"} != {"track", "models", "seeds", "packets"}:
        raise ValueError("Invalid plan fields")
    if plan["track"] == "inquiry-1":
        engine = Inquiry
    elif plan["track"] == "inquiry-2":
        from .inquiry2 import Inquiry2

        engine = Inquiry2
    elif plan["track"] == "inquiry-5":
        from .inquiry5 import Inquiry5

        engine = Inquiry5
    elif plan["track"] == "inquiry-4":
        from .inquiry3 import Inquiry4

        engine = Inquiry4
    elif plan["track"] == "inquiry-3":
        from .inquiry3 import Inquiry3

        engine = Inquiry3
    else:
        raise ValueError("Unsupported inquiry track")
    for key in ("models", "seeds", "packets"):
        items = plan[key]
        if (not isinstance(items, list) or not items
                or not all(isinstance(s, str) and s.strip() for s in items)
                or len(items) != len(set(items))):
            raise ValueError(f"Expected distinct nonempty strings in {key}")
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", model) for model in plan["models"]):
        raise ValueError("Invalid model name")
    if len(plan["seeds"]) != len(plan["packets"]):
        raise ValueError("Missing or extra packet IDs")
    for draw, seed in enumerate(plan["seeds"]):
        lab = engine(seed)
        packet = lab.packet(pilot=True) if "packet_revision" in plan else lab.packet()
        if packet["packet_id"] != plan["packets"][draw]:
            raise ValueError(f"Packet ID mismatch for draw {draw}")
    return plan, engine


def _inventory(directory, plan):
    expected = {f"{model}-{draw}.jsonl"
                for model in plan["models"] for draw in range(len(plan["seeds"]))}
    found = set()
    for path in directory.rglob("*"):
        if path.name.lower().endswith(".jsonl"):
            if (path.parent != directory or path.name not in expected
                    or path.is_symlink() or not path.is_file()):
                raise ValueError(f"Unexpected transcript {path}")
            found.add(path.name)
    if "sha256" in plan:
        hashes = plan["sha256"]
        if not isinstance(hashes, dict) or set(hashes) != found:
            raise ValueError("Transcript inventory differs from sha256 manifest")
    return found


def _episode(path, lab, hashes, *, report_checks=False):
    raw = path.read_bytes()
    if hashes is not None and hashlib.sha256(raw).hexdigest() != hashes[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    if not raw:
        raise ValueError(f"Empty transcript {path.name}")
    episode = {"status": "incomplete", "runs": 0}
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            record = json.loads(line.decode("utf-8"), object_pairs_hook=_object)
            if not isinstance(record, dict) or set(record) != {"action", "result"}:
                raise ValueError("Expected action and result")
            encode(record["action"])  # Reject nonfinite values even in ungraded fields.
            result = lab.step(record["action"])
            # Canonical JSON distinguishes integers from equal-valued booleans.
            if encode(result) != encode(record["result"]):
                raise ValueError("Recorded result does not match replay")
        except (ValueError, OverflowError, RecursionError) as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
        if "passed" in result:
            episode["status"] = "passed" if result["passed"] else "failed"
            if report_checks and "checks" in result:
                episode["failed_checks"] = [name for name, ok in result["checks"].items() if not ok]
            if report_checks and "error" in result:
                episode["error"] = result["error"]
        else:
            episode["runs"] += 1
    return episode


def replay(directory: Path) -> dict:
    """Return verified counts over all planned draws, including absent logs."""
    directory = Path(directory)
    plan, engine = _read_plan(directory)
    found = _inventory(directory, plan)
    report_checks = plan["track"] in ("inquiry-3", "inquiry-4", "inquiry-5")
    counts = dict.fromkeys(_STATUSES, 0)
    models = {}
    for model in plan["models"]:
        draws = []
        totals = dict.fromkeys(_STATUSES, 0)
        for draw, seed in enumerate(plan["seeds"]):
            path = directory / f"{model}-{draw}.jsonl"
            if path.name in found:
                episode = _episode(path, engine(seed), plan.get("sha256"), report_checks=report_checks)
            else:
                episode = {"status": "missing", "runs": 0}
            if report_checks:
                episode.setdefault("failed_checks", None)
            draws.append({"draw": draw, **episode})
            totals[episode["status"]] += 1
            counts[episode["status"]] += 1
        models[model] = {"counts": totals, "runs": sum(d["runs"] for d in draws), "draws": draws}
        if plan["track"] == "inquiry-5":
            # Describe actual submitted passes. Shorter budgets were never
            # imposed on the contestants, so these are not new grades.
            models[model]["passes_by_run_count"] = {
                str(limit): sum(d["status"] == "passed" and d["runs"] <= limit for d in draws)
                for limit in (30, 60, 90, 120)
            }
    return {"track": plan["track"], "draws": len(plan["seeds"]), "counts": counts,
            "runs": sum(m["runs"] for m in models.values()), "models": models,
            "sha256_verified": "sha256" in plan}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        report = replay(args.directory)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
