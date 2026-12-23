"""Replay the fixed 200-task benchmark, independently of historical run metadata."""

import argparse
import hashlib
import html
import json
import math
import re
from datetime import date
from pathlib import Path

from ..grader import grade_submission
from ..loader import load_suite, repo_root

# Preserve the original packet roster even when more suites are installed.
SUITES = {
    "cardiovascbench": 8,
    "clinical_longitudinal": 8,
    "coupling_pilot": 9,
    "ddrbench": 6,
    "ecmbench": 6,
    "epidriftbench": 8,
    "hard_frontier": 14,
    "lab_discovery": 6,
    "lysosome_er_bench": 6,
    "mitobench": 10,
    "polfidelitybench": 35,
    "proteostasisbench": 6,
    "senescencebench": 11,
    "stemnichebench": 6,
    "telobench": 35,
    "trajectorybench": 6,
    "vision_bio": 8,
    "wholebody_organs": 12,
}
TOTAL = sum(SUITES.values())


def _read(path, digest=None):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate key")
        return obj

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Non-finite number")
        return value

    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Submission hash mismatch for {path}")
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique,
            parse_constant=finite,
            parse_float=finite,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {path} ({exc})") from exc


def _manifest(root):
    manifest = _read(root / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"date", "version", "models"}
        or not isinstance(manifest["date"], str)
        or date.fromisoformat(manifest["date"]).isoformat() != manifest["date"]
        or not isinstance(manifest["version"], str)
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", manifest["version"])
        or not isinstance(manifest["models"], list)
        or not manifest["models"]
    ):
        raise ValueError("Expected a dated, versioned manifest with a model roster")
    slugs, names = set(), set()
    folder = root / "submissions"
    if folder.is_symlink():
        raise ValueError("Unexpected submissions link")
    for model in manifest["models"]:
        if (
            not isinstance(model, dict)
            or set(model) != {"slug", "name", "note", "files"}
            or not isinstance(model["slug"], str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", model["slug"])
            or not isinstance(model["name"], str)
            or not model["name"].strip()
            or not isinstance(model["note"], str)
            # Match the browser's 1,500 UTF-16 code unit limit, including emoji.
            or len(model["note"].encode("utf-16-le")) > 3000
            or not isinstance(model["files"], dict)
            or model["files"].keys() - SUITES.keys()
            or not all(
                isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d)
                for d in model["files"].values()
            )
        ):
            raise ValueError("Invalid model, suite or digest in manifest")
        slug, name = model["slug"], model["name"].strip().casefold()
        if slug in slugs or name in names:
            raise ValueError(f"Duplicate model {slug} or display name")
        slugs.add(slug)
        names.add(name)
        directory = folder / slug
        if directory.is_symlink():
            raise ValueError(f"Unexpected submissions link for {slug}")
        expected = {f"{sid}.json" for sid in model["files"]}
        actual = set()
        if directory.exists():
            for path in directory.iterdir():
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Unexpected submission path {path}")
                actual.add(path.name)
        if expected != actual:
            raise ValueError(f"Submission inventory mismatch for {slug}")
    if folder.exists() and any(
        not p.is_dir() or p.name not in slugs for p in folder.iterdir()
    ):
        raise ValueError("Unexpected entry in submission inventory")
    return manifest


def _row(root, model, suites):
    slug = model["slug"]
    scores = {}
    for sid, suite in suites.items():
        submission = {"suite_id": sid, "answers": {}}
        if sid in model["files"]:
            path = root / "submissions" / slug / f"{sid}.json"
            submission = _read(path, model["files"][sid])
            if (
                not isinstance(submission, dict)
                or set(submission) != {"suite_id", "answers"}
                or submission["suite_id"] != sid
                or not isinstance(submission["answers"], dict)
                or not all(
                    isinstance(a, dict) and a for a in submission["answers"].values()
                )
            ):
                raise ValueError(f"Malformed submission in {path}")
            unknown = submission["answers"].keys() - {t["id"] for t in suite["tasks"]}
            if unknown:
                raise ValueError(f"Unknown task IDs in {path} ({sorted(unknown)})")
        # Keep every task in the suite. The public grader fails omissions and refusals.
        report = grade_submission(suite, submission)
        scores[sid] = {
            "passed": report.passed_tasks,
            "total": report.total_tasks,
            "attempted": len(submission["answers"]),
        }
    passed = sum(s["passed"] for s in scores.values())
    attempted = sum(s["attempted"] for s in scores.values())
    return {
        "slug": slug,
        "name": model["name"],
        "rank": None,
        "passed": passed,
        "total": TOTAL,
        "attempted": attempted,
        "score": 100 * passed / TOTAL if attempted else None,
        "suites": scores,
        "note": model["note"],
    }


def replay(root: Path) -> dict:
    manifest = _manifest(root)
    suites = {}
    for sid, count in SUITES.items():
        suite, _ = load_suite(repo_root() / "benchmarks" / sid / "suite.json")
        ids = [task["id"] for task in suite["tasks"]]
        if suite["suite_id"] != sid or len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"Unexpected task inventory for {sid}")
        suites[sid] = suite
    rows = [_row(root, model, suites) for model in manifest["models"]]
    rows.sort(key=lambda r: (not r["attempted"], -r["passed"], r["name"].casefold()))
    for i, row in enumerate(rows):
        if row["attempted"]:
            row["rank"] = (
                rows[i - 1]["rank"]
                if i and row["passed"] == rows[i - 1]["passed"]
                else i + 1
            )
    return {
        "version": manifest["version"],
        "date": manifest["date"],
        "total": TOTAL,
        "suites": SUITES.copy(),
        "rows": rows,
    }


def markdown(report):
    def cell(text):
        return html.escape(" ".join(text.split()), quote=False).replace("|", "&#124;")

    lines = [
        "# BioTwinBench overall scores",
        "",
        f"{report['date']} · v{report['version']} · [Interactive scores](https://labs.flygonlc.com/aging/bench) · [Protocol](../../spec/overall_plan.md) · [Results](results.json) · [Submission hashes](manifest.json)",
        "",
        "Each of the 200 tasks is worth half a point. Missing answers and explicit refusals earn zero. Attempts count nonempty answer objects, including refusals. Models without any answers remain unranked. Ties share a rank.",
        "",
        "The tasks are public, so prior exposure is possible. Separate work folders and instructions provided no technical isolation. Astra administered the round and competed in a separate session.",
        "",
        "TeloBench covers telomeres. PolFidelityBench covers polymerase fidelity. Both suites already count toward Overall. The five separate aging experiments carry no extra points.",
        "",
        "| Rank | Model | Overall / 100 | Passed | TeloBench | PolFidelityBench | Attempted | Notes |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        name = cell(row["name"])
        score = "Unscored"
        if row["attempted"]:
            name = f"[{name}](submissions/{row['slug']}/)"
            score = f"{row['score']:.1f}"

        def fraction(stats, attempted=row["attempted"]):
            return f"{stats['passed']}/{stats['total']}" if attempted else "—"

        telo = fraction(row["suites"]["telobench"])
        pol = fraction(row["suites"]["polfidelitybench"])
        lines.append(
            f"| {row['rank'] or '—'} | {name} | {score} | {fraction(row)} | {telo} | {pol} | {row['attempted']} | {cell(row['note'])} |"
        )
    return "\n".join(lines) + "\n"


def configure(parser):
    parser.add_argument("--archive", type=Path, default=Path("evals/overall"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--check", action="store_true", help="Compare both reports with a fresh replay"
    )
    actions.add_argument(
        "--write-reports", action="store_true", help="Save JSON and Markdown results"
    )
    parser.set_defaults(func=command)


def command(args):
    report = replay(args.archive)
    data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    for name, content in (
        ("results.json", data),
        ("LEADERBOARD.md", markdown(report)),
    ):
        path = args.archive / name
        if args.check and path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Archived {name} differs from replay")
        if args.write_reports:
            path.write_text(content, encoding="utf-8", newline="\n")
    print(data, end="")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    try:
        return command(parser.parse_args(argv))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
