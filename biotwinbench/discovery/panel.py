"""Predeclare a paired pilot, grade at a fixed denominator, and replay retired panels."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from . import FORMS, catalog
from .rounds import (
    LIVE,
    _grade,
    _round_lock,
    digest,
    encode,
    generate,
    index,
    preflight,
    read,
    read_receipt,
    write,
)


def validate_models(models):
    if (
        set(models) & {"round", "operator", "plan.json"}
        or len(set(models)) != len(models)
        or len(models) < 2
        or not all(re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,60}", m) for m in models)
    ):
        raise ValueError("Declare at least two distinct lower-case model slugs")


def prepare(root, models, stress=False, full=False):
    validate_models(models)
    root.mkdir(mode=0o700, parents=True)
    indices = list(range(30)) if full else list(range(21 if stress else 20, 30, 2))
    info = generate(root / "round", indices=indices, stress=stress)
    write(root / "plan.json", dict(models=models, full_design=full, **info))
    for model in models:
        shutil.copytree(root / "round", root / "operator" / model)
        (root / model).mkdir()
    return info


def result(root):
    plan = read(root / "plan.json")
    models = plan["models"]
    validate_models(models)
    excluded = plan.get("exclusions", {})
    if (
        not isinstance(excluded, dict)
        or set(excluded) - set(models)
        or any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values())
    ):
        raise ValueError("Invalid documented exclusions")
    canonical = index(root / "round")
    if canonical["mode"] != "blind" or plan["packet_id"] != canonical["packet_id"]:
        raise ValueError("Expected original blind round")
    stress = canonical.get("stress", False)
    full = plan.get("full_design", False)
    indices = list(range(30)) if full else list(range(21 if stress else 20, 30, 2))
    expected = {f"{slot['id']}-{form}" for slot in catalog() if slot["index"] in indices for form in FORMS}
    if expected != canonical["tasks"].keys():
        raise ValueError("Incomplete or unexpected pilot inventory")
    # Acquire all session locks before freezing anything. No results leave the
    # operator until every participant is either committed or explicitly excluded.
    with ExitStack() as locks:
        for model in sorted(models):
            locks.enter_context(_round_lock(root / "operator" / model, grading=True))
        return _locked_result(root, canonical, plan, indices, expected, excluded)


def _locked_result(root, canonical, plan, indices, expected, excluded):
    models = plan["models"]
    full = plan.get("full_design", False)
    stress = canonical.get("stress", False)
    entries = {}
    for model in models:
        operator = root / "operator" / model
        if index(operator) != canonical:
            raise ValueError("Different packets or keys across models")
        submission = root / model / "submission.json"
        if submission.is_file():
            entries[model] = read(submission)
            preflight(operator / "public", entries[model])
    pending = set(models) - entries.keys() - excluded.keys()
    if pending:
        raise ValueError(f"Waiting for submissions or documented exclusions: {sorted(pending)}")
    seal = root / "round/private/panel-seal.json"
    commitment = dict(
        packet_id=plan["packet_id"],
        exclusions=excluded,
        submissions={m: digest(entry) for m, entry in entries.items()},
    )
    try:
        write(seal, commitment)
    except FileExistsError:
        if read(seal) != commitment:
            raise ValueError("Panel submissions and exclusions already frozen") from None
    panel = {}
    for model in models:
        if model not in entries:
            panel[model] = {"status": "no_submission"}
            continue
        report = _grade(root / "operator" / model, entries[model])
        summary = report["summary"]
        # One matched slot across ten suites, two forms. No pooled ceiling.
        counts = []
        for i in indices:
            group = [r for r in report["rows"] if r["id"].endswith(f"-{i + 1:02d}")]
            counts.append(
                dict(
                    slot=i + 1,
                    n=len(group),
                    passed=sum(r["passed"] for r in group),
                    valid=sum(r["status"] == "ok" for r in group),
                )
            )
        panel[model] = {
            "status": "complete" if summary["valid"] == len(expected) else "incomplete",
            "submission_sha256": report["submission_sha256"],
            "draws": counts,
            "summary": summary,
            "tasks": {
                r["id"] + "-" + r["form"]: [r["status"], r["passed"], round(r["quality"], 6)]
                for r in report["rows"]
            },
        }
    for model, reason in excluded.items():
        panel[model].update(status="excluded", reason=reason)
    exceeded = any(
        4 * d["passed"] > d["n"]
        for v in panel.values()
        if v["status"] != "excluded"
        for d in v.get("draws", [])
        if d["slot"] >= 21
    )
    complete = all(m["status"] == "complete" for m in panel.values())
    return dict(
        protocol=canonical["protocol"],
        packet_id=canonical["packet_id"],
        stress=stress,
        **({"full_design": True} if full else {}),
        models=panel,
        complete=complete,
        ceiling="exceeded" if exceeded else ("met_on_panel" if complete else "inconclusive"),
    )


def retire(root, dest):
    """Explicitly declassify an exhausted synthetic/retrospective pilot for replay."""
    results = result(root)
    dest.mkdir(mode=0o700, parents=True)
    write(dest / "results.json", results)
    files = {}
    # No arbitrary workspace, solver scripts, seeds or tokens in the archive.
    tasks = index(root / "round")["tasks"]
    for sub, header in (("public", "manifest"), ("private", "index")):
        for stem in (header, *tasks):
            p = root / "round" / sub / f"{stem}.json"
            files[p.relative_to(root).as_posix()] = read(p)
    for model in results["models"]:
        if "submission_sha256" in results["models"][model]:
            submission = read(root / model / "submission.json")
            if digest(submission) != results["models"][model]["submission_sha256"]:
                raise ValueError("Entry changed during retirement")
            files[f"{model}/submission.json"] = submission
        for task, metadata in tasks.items():
            path = root / "operator" / model / "private" / f"{task}.receipt"
            if metadata["suite"] in LIVE and path.is_file():
                files[path.relative_to(root).as_posix()] = read_receipt(path)
    with (dest / "retired.json.gz").open("xb") as out:
        out.write(gzip.compress(encode(files), mtime=0))
    return results


def _matches(actual, recorded):
    """Allow floating point roundoff across Python versions, never a changed decision."""
    if type(actual) is not type(recorded):
        return False
    if isinstance(actual, float):
        return abs(actual - recorded) <= 1e-12
    if isinstance(actual, dict):
        return actual.keys() == recorded.keys() and all(_matches(v, recorded[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(recorded) and all(_matches(a, b) for a, b in zip(actual, recorded))
    return actual == recorded


def replay(archive):
    # Never extract filenames from an untrusted archive. Rebuild only the
    # predeclared task, model and receipt paths.
    recorded = read(archive / "results.json")
    models = list(recorded["models"])
    validate_models(models)
    with gzip.open(archive / "retired.json.gz", "rb") as stream:
        content = stream.read((64 << 20) + 1)
        if len(content) > 64 << 20:
            raise ValueError("Oversize archive")
        data = json.loads(content)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exclusions = {m: r["reason"] for m, r in recorded["models"].items() if r["status"] == "excluded"}
        write(
            root / "plan.json",
            dict(
                models=models,
                exclusions=exclusions,
                packet_id=recorded["packet_id"],
                full_design=recorded.get("full_design", False),
            ),
        )
        for sub, name in [("public", "manifest.json"), ("private", "index.json")]:
            folder = root / "round" / sub
            folder.mkdir(parents=True)
            write(folder / name, data[f"round/{sub}/{name}"])
            for slot in catalog():
                for form in FORMS:
                    path = folder / f"{slot['id']}-{form}.json"
                    rel = path.relative_to(root).as_posix()
                    if rel in data:
                        write(path, data[rel])
        for model in models:
            folder = root / "operator" / model
            shutil.copytree(root / "round", folder)
            (root / model).mkdir()
            for path in [
                root / model / "submission.json",
                *[p.with_suffix(".receipt") for p in (folder / "private").glob("*.json")],
            ]:
                rel = path.relative_to(root).as_posix()
                if rel in data:
                    write(path, data[rel])
        report = result(root)
        if not _matches(report, recorded):
            raise ValueError("Retired pilot changed on replay")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "grade", "retire", "replay"):
        command = actions.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "prepare":
            command.add_argument("--models", nargs="+", required=True)
            command.add_argument("--stress", action="store_true")
            command.add_argument("--full", action="store_true", help="Issue all 300 paired slots")
        if name == "retire":
            command.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        output = prepare(args.root, args.models, args.stress, args.full)
    elif args.action == "retire":
        output = retire(args.root, args.destination)
    elif args.action == "replay":
        output = replay(args.root)
    else:
        output = result(args.root)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
