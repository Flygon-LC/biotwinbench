"""Command-line tools for independent, evaluator-owned discovery rounds."""

import json
from pathlib import Path

from . import FORMS, PROTOCOL, SUITES, TIERS, catalog, frontier
from .rounds import generate, grade, play, preflight, read
from .scoring import POINTS, WEIGHTS


def configure(parent):
    parser = parent.add_parser("discovery", help="Paired challenges and hidden-system transfer tests")
    parser.set_defaults(func=run, discovery_parser=parser)
    commands = parser.add_subparsers(dest="action", required=True)
    frontier.configure(commands)
    commands.add_parser("list", help="List tasks, objectives, tiers and scoring matrix")
    new = commands.add_parser("new", help="Create a new evaluator-owned round")
    new.add_argument("folder", type=Path)
    new.add_argument("--suites", nargs="+", choices=list(SUITES))
    new.add_argument("--slots", nargs="+", type=int, choices=range(1, 31))
    new.add_argument("--practice-seed", type=int, help="Reproducible development only")
    live = commands.add_parser("play", help="Host a one-shot blackbox or marathon JSONL session")
    live.add_argument("folder", type=Path)
    live.add_argument("task", help="For example marathon-01-A")
    dry = commands.add_parser("preflight", help="Validate coverage and envelopes without freezing answers")
    dry.add_argument("public", type=Path)
    dry.add_argument("submission", type=Path)
    score = commands.add_parser("grade", help="Freeze the first blind submission, score or replay")
    score.add_argument("folder", type=Path)
    score.add_argument("submission", type=Path)
    score.add_argument("--summary", action="store_true")
    checks = commands.add_parser("check", help="Test reference and naive controls on matched cases")
    checks.add_argument("--draws", type=int, default=1)
    checks.add_argument("--seed", type=int, default=123)
    for sub in (new, checks):
        sub.add_argument("--stress", action="store_true", help="Use the hardened variants")
    legacy = commands.add_parser("knowledge", help="Report frozen control performance and failure reasons")
    legacy.add_argument("--runs-dir", type=Path, default=Path("evals/runs"))


def run(args):
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        args.discovery_parser.error(str(exc))


def _run(args):
    if args.action == "frontier":
        return frontier.run(args)
    if args.action == "list":
        result = dict(
            protocol=PROTOCOL,
            tiers=TIERS,
            forms=FORMS,
            weights=WEIGHTS,
            suites={
                s: dict(name=v.name, objective=v.objective, layer=v.layer, points=POINTS[s])
                for s, v in SUITES.items()
            },
            tasks=catalog(),
        )
    elif args.action == "new":
        indices = [i - 1 for i in args.slots] if args.slots else None
        result = generate(args.folder, args.suites, indices, args.practice_seed, args.stress)
    elif args.action == "preflight":
        result = preflight(args.public, read(args.submission))
    elif args.action == "grade":
        result = grade(args.folder, read(args.submission))
        if args.summary:
            del result["rows"]
    elif args.action == "play":
        play(args.folder, args.task)
        return 0
    elif args.action == "knowledge":
        from .knowledge import report

        result = report(args.runs_dir)
    else:
        from .controls import check

        result = check(args.seed, args.draws, args.stress)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(
        (args.action == "check" and not result["ok"])
        or (args.action == "preflight" and not result["ready"])
    )
