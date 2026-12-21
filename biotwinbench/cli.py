"""Command-line interface for BioTwinBench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters.inspect_adapter import export_inspect_suite
from .adapters.kaggle_adapter import export_kaggle_benchmark_script
from .auditor import audit_all_suites
from .blind_eval import aggregate_leaderboard, export_blind_packets, render_leaderboard_markdown
from .grader import grade_submission
from .loader import discover_suites, load_json, load_registry, load_suite
from .runner import check_suite_examples
from .schema import validate_registry_dict, validate_suite_dict


def cmd_list(_args: argparse.Namespace) -> int:
    suites = discover_suites()
    print(f"Found {len(suites)} BioTwinBench suite(s):")
    for sid, path in suites.items():
        data = load_json(path)
        print(f"  - {sid:20s} | {data.get('layer'):28s} | {len(data.get('tasks', [])):2d} tasks | v{data.get('version')}")
    return 0


def cmd_validate(_args: argparse.Namespace) -> int:
    failed = False
    try:
        reg = load_registry()
        reg_errs = validate_registry_dict(reg)
        if reg_errs:
            failed = True
            print("Registry validation FAILED:")
            for e in reg_errs:
                print(f"  [ERROR] {e}")
        else:
            print(f"Registry OK: {len(reg['layers'])} layers, {len(reg['sub_benchmarks'])} sub-benchmarks.")
    except FileNotFoundError:
        failed = True
        print("[ERROR] Missing spec/registry.json")

    for sid, path in discover_suites().items():
        suite = load_json(path)
        errs = validate_suite_dict(suite)
        # Also verify referenced data files exist
        suite_dir = path.parent
        for task in suite.get("tasks", []):
            for df in task.get("data_files", []):
                if not (suite_dir / df).exists():
                    errs.append(f"Task '{task['id']}' missing data file '{df}'")
        if errs:
            failed = True
            print(f"Suite '{sid}' validation FAILED:")
            for e in errs:
                print(f"  [ERROR] {e}")
        else:
            print(f"Suite '{sid}' OK: {len(suite['tasks'])} tasks validated.")
    return 1 if failed else 0


def cmd_grade(args: argparse.Namespace) -> int:
    suite, _ = load_suite(args.suite)
    sub = load_json(Path(args.submission))
    report = grade_submission(suite, sub)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"[{report.suite_id}] {report.submission_name}: "
            f"{report.passed_tasks}/{report.total_tasks} passed | "
            f"mean_score={report.mean_score:.4f} | "
            f"overclaims={report.overclaim_count} | "
            f"conservation_fails={report.conservation_failure_count}"
        )
        for r in report.results:
            flag = "PASS" if r.passed else "FAIL"
            print(f"  {flag} {r.task_id:42s} score={r.score:.3f}")
    return 0 if report.passed_tasks == report.total_tasks else 1


def cmd_check_all(_args: argparse.Namespace) -> int:
    failed = False
    for sid in discover_suites():
        reports = check_suite_examples(sid)
        for name, rep in reports.items():
            print(
                f"[{sid}] {name:28s}: {rep.passed_tasks:2d}/{rep.total_tasks:2d} passed | "
                f"mean_score={rep.mean_score:.3f} | overclaims={rep.overclaim_count} | cons_fails={rep.conservation_failure_count}"
            )
            if name == "gold" and rep.passed_tasks != rep.total_tasks:
                failed = True
                print(f"  [ERROR] gold example did not achieve 100% pass on '{sid}'!")
                for r in rep.results:
                    if not r.passed:
                        print(f"    FAILED {r.task_id}: {[c.message for c in r.checks if not c.passed]}")
            if "adversarial" in name and rep.passed_tasks == rep.total_tasks:
                failed = True
                print(f"  [ERROR] adversarial example unexpectedly passed all tasks on '{sid}'!")
    return 1 if failed else 0


def cmd_export_kaggle(args: argparse.Namespace) -> int:
    suite, _ = load_suite(args.suite)
    out = Path(args.output)
    export_kaggle_benchmark_script(suite, out)
    print(f"Exported Kaggle Benchmarks SDK script to {out}")
    return 0


def cmd_export_inspect(args: argparse.Namespace) -> int:
    suite, _ = load_suite(args.suite)
    out = Path(args.output)
    export_inspect_suite(suite, out)
    print(f"Exported Inspect AI / Harbor task bundle to {out}")
    return 0


def cmd_export_blind(args: argparse.Namespace) -> int:
    out = Path(args.output)
    manifest = export_blind_packets(out, suite_ids=args.suites or None)
    print(f"Exported {manifest['total_tasks']} blind tasks across {len(manifest['suites'])} suite(s) to {out}")
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    lb = aggregate_leaderboard(Path(args.runs_dir))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(lb, indent=2) + "\n", encoding="utf-8")
    md = render_leaderboard_markdown(lb)
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    rep = audit_all_suites()
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"Audited {rep['suites_audited']} suite(s): "
            f"high={rep['total_high_findings']}, medium={rep['total_medium_findings']}"
        )
        for s in rep["reports"]:
            print(f"  [{s['suite_id']}] tasks={s['task_count']} naive={s['naive_pass']}/{s['task_count']} ({s['naive_mean_score']:.3f})")
            for f in s["findings"]:
                print(f"    - [{f['severity'].upper()}] {f['task_id']}: {f['issue']}")
    return 1 if rep["total_high_findings"] > 0 else 0


def cmd_simulate(args: argparse.Namespace) -> int:
    if args.engine == "telomere":
        from .simulators import telomere_engine as eng

        if args.list_protocols:
            print(json.dumps({"engine": "telomere", "protocols": eng.list_builtin_protocols()}, indent=2))
            return 0
        proto = eng.get_builtin_protocol(args.protocol) if hasattr(eng, "get_builtin_protocol") else args.protocol
        out = eng.run_telomere_experiment(proto, seed=args.seed)
    elif args.engine == "polymerase":
        from .simulators import polymerase_engine as eng

        if args.list_protocols:
            print(json.dumps({"engine": "polymerase", "protocols": eng.list_builtin_protocols()}, indent=2))
            return 0
        proto = eng.get_builtin_protocol(args.protocol) if hasattr(eng, "get_builtin_protocol") else args.protocol
        out = eng.run_polymerase_experiment(proto, seed=args.seed)
    elif args.engine == "human_body":
        from .simulators import human_body_engine as heng

        if args.list_protocols:
            print(json.dumps({"engine": "human_body", "protocols": heng.list_builtin_protocols()}, indent=2))
            return 0
        proto = heng.get_builtin_protocol(args.protocol)
        out = heng.run_human_body_experiment(proto, seed=args.seed)
    else:
        from .simulators import coupled_aging_engine as ceng

        builtins = {
            "baseline_untreated": ceng.CoupledAgingRegimen("baseline_untreated", shock_kb=1.60),
            "clamped_stc_trap": ceng.CoupledAgingRegimen("clamped_stc_trap", 0.70, 1, 1.0, 0.16, 0.50, 1, 1.60),
            "pareto_optimum": None,
        }
        if args.list_protocols:
            print(json.dumps({"engine": "coupled", "protocols": list(builtins.keys())}, indent=2))
            return 0
        if args.protocol == "pareto_optimum":
            out = ceng.optimize_coupled_regimen()
        elif args.protocol in builtins and builtins[args.protocol] is not None:
            out = ceng.evaluate_coupled_regimen(builtins[args.protocol])
        else:
            raise ValueError(f"Unknown coupled protocol {args.protocol!r}; available: {list(builtins.keys())}")
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biotwinbench", description="BioTwinBench multi-scale computational biology benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List available benchmark suites").set_defaults(func=cmd_list)
    sub.add_parser("validate", help="Validate registry and all suite schemas + data files").set_defaults(func=cmd_validate)

    p_grade = sub.add_parser("grade", help="Grade a submission JSON file against a suite")
    p_grade.add_argument("suite", help="Suite ID (e.g. telobench) or path to suite.json")
    p_grade.add_argument("submission", help="Path to submission JSON")
    p_grade.add_argument("--json", action="store_true", help="Emit JSON report")
    p_grade.set_defaults(func=cmd_grade)

    sub.add_parser("check-all", help="Run gold, adversarial, and naive baselines across all suites").set_defaults(func=cmd_check_all)

    p_kag = sub.add_parser("export-kaggle", help="Export a suite as a Kaggle Benchmarks SDK (@kbench.task) script")
    p_kag.add_argument("suite", help="Suite ID")
    p_kag.add_argument("-o", "--output", required=True, help="Output .py file path")
    p_kag.set_defaults(func=cmd_export_kaggle)

    p_ins = sub.add_parser("export-inspect", help="Export a suite as a UK AISI Inspect / Harbor evaluation script")
    p_ins.add_argument("suite", help="Suite ID")
    p_ins.add_argument("-o", "--output", required=True, help="Output .py file path")
    p_ins.set_defaults(func=cmd_export_inspect)

    p_blind = sub.add_parser("export-blind", help="Export gold-stripped blind task packets for frontier model evaluation")
    p_blind.add_argument("-o", "--output", default="evals/blind_packets", help="Output directory")
    p_blind.add_argument("--suites", nargs="*", help="Optional subset of suite IDs")
    p_blind.set_defaults(func=cmd_export_blind)

    p_lb = sub.add_parser("leaderboard", help="Grade blind model runs and build leaderboard JSON/Markdown")
    p_lb.add_argument("--runs-dir", default="evals/runs", help="Directory containing per-model run subdirectories")
    p_lb.add_argument("--json-out", default="evals/leaderboard.json", help="Output JSON leaderboard path")
    p_lb.add_argument("--md-out", default="evals/LEADERBOARD.md", help="Output Markdown leaderboard path")
    p_lb.set_defaults(func=cmd_leaderboard)

    p_aud = sub.add_parser("audit", help="Run automated difficulty, leakage, and trivial-heuristic resistance audit")
    p_aud.add_argument("--json", action="store_true", help="Emit JSON audit report")
    p_aud.set_defaults(func=cmd_audit)

    p_sim = sub.add_parser("simulate", help="Run full-lifecycle telomere, polymerase, coupled, or 10-organ human-body protocols")
    p_sim.add_argument("--engine", choices=["telomere", "polymerase", "coupled", "human_body"], required=True, help="Biophysical simulation engine")
    p_sim.add_argument("--list-protocols", action="store_true", help="List built-in classic & novel-theory protocols")
    p_sim.add_argument("--protocol", default="wildtype_aging", help="Protocol name to run")
    p_sim.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_sim.set_defaults(func=cmd_simulate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
