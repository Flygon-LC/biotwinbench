"""Command-line interface for BioTwinBench."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .adapters.inspect_adapter import export_inspect_suite
from .adapters.kaggle_adapter import export_kaggle_benchmark_script
from .adapters.multiformat_adapter import export_bio_formats, export_huggingface_dataset
from .auditor import audit_all_suites
from .blind_eval import (
    aggregate_leaderboard,
    export_blind_packets,
    render_leaderboard_markdown,
)
from .grader import grade_submission
from .loader import discover_suites, load_json, load_registry, load_suite
from .runner import check_suite_examples
from .schema import validate_registry_dict, validate_suite_dict
from .sealed import grade_sealed_submission, seal_suite, verify_sealed_bundle


def cmd_list(_args: argparse.Namespace) -> int:
    suites = discover_suites()
    print(f"Found {len(suites)} fixed suites. See 'discovery list' for the 10 procedural suites.")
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
    export_kaggle_benchmark_script(suite, out, private_split=bool(args.private_split))
    mode = "PRIVATE-SPLIT " if args.private_split else ""
    print(f"Exported Kaggle Benchmarks SDK {mode}script to {out}")
    return 0


def _resolve_seal_key(args: argparse.Namespace) -> str:
    key = getattr(args, "key", None) or os.environ.get(getattr(args, "key_env", "BTB_SEAL_KEY") or "BTB_SEAL_KEY", "")
    if not key:
        raise ValueError("Provide a seal key via --key or environment variable (default BTB_SEAL_KEY).")
    return key


def cmd_seal(args: argparse.Namespace) -> int:
    res = seal_suite(
        args.suite,
        Path(args.output),
        _resolve_seal_key(args),
        release_date=args.reveal_date,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_verify_sealed(args: argparse.Namespace) -> int:
    key = args.key or (os.environ.get(args.key_env, "") if args.key_env else "") or None
    res = verify_sealed_bundle(Path(args.bundle), secret_key=key)
    print(json.dumps(res, indent=2))
    return 0


def cmd_grade_sealed(args: argparse.Namespace) -> int:
    receipt = grade_sealed_submission(Path(args.bundle), Path(args.submission), _resolve_seal_key(args))
    print(json.dumps(receipt, indent=2))
    rep = receipt["report"]
    return 0 if rep["passed_tasks"] == rep["total_tasks"] else 1


def cmd_lab(args: argparse.Namespace) -> int:
    from .simulators import closed_loop_lab as lab

    if args.lab_cmd == "list":
        print(json.dumps({"episodes": lab.list_lab_episodes()}, indent=2))
        return 0
    if args.lab_cmd == "run-reference":
        res = lab.run_reference_agent(args.episode, seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1
    if args.lab_cmd == "run-naive":
        res = lab.run_naive_agent(args.episode, seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0
    if args.lab_cmd == "catalog":
        sess = lab.LabSession(args.episode, seed=args.seed)
        print(json.dumps(sess.catalog(), indent=2))
        return 0
    if args.lab_cmd == "live-baselines":
        from .live_lab_eval import run_heldout_baselines

        print(json.dumps(run_heldout_baselines(), indent=2))
        return 0
    raise ValueError(f"Unknown lab subcommand: {args.lab_cmd}")


def cmd_export_inspect(args: argparse.Namespace) -> int:
    suite, _ = load_suite(args.suite)
    out = Path(args.output)
    export_inspect_suite(suite, out)
    print(f"Exported Inspect AI / Harbor task bundle to {out}")
    return 0


def _seed(args):
    if args.seed_file is not None:
        seed = Path(args.seed_file).read_text(encoding="utf-8").strip()
        from .challenge.rounds import validate_private_seed

        validate_private_seed(seed)
        return seed
    return args.seed


def _seed_options(parser, required=True):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--seed", help="Seed for a procedural challenge packet (public testing)")
    group.add_argument("--seed-file", help="Read a private seed from an operator-only file")


def cmd_grade_challenge(args):
    from .challenge.rounds import load_object, score_round

    seed, submission = _seed(args), load_object(Path(args.submission))
    if args.suites == ["biophysics"]:
        from .challenge.bio_panel import _summarize_draw, build_biophysics_round

        suite, packet, _ = build_biophysics_round(seed)
        if submission.get("packet_id") != packet["packet_id"]:
            raise ValueError("Submission belongs to a different packet or is missing packet_id")
        report = _summarize_draw(suite, submission) | {"packet_id": packet["packet_id"]}
    else:
        report = score_round(seed, submission, args.suites)
    print(json.dumps(report, indent=2))
    return 0


def cmd_experiment(args):
    from .challenge.active import serve

    return serve(args.family, _seed(args), sys.stdin, sys.stdout)


def cmd_export_blind(args: argparse.Namespace) -> int:
    seed = _seed(args)
    if seed is not None:
        from .challenge.rounds import export_round

        if not args.output:
            raise ValueError("Choose a new challenge output directory with -o")
        if args.suites == ["biophysics"]:
            from .challenge.bio_panel import build_biophysics_round
            from .challenge.rounds import write_packet

            _, packet, _ = build_biophysics_round(seed)
            digest, size = write_packet(packet, Path(args.output))
        else:
            digest, size = export_round(seed, Path(args.output), args.suites)
        print(f"Exported {size} challenge tasks with packet ID {digest}")
        return 0
    out = Path(args.output or "exports/blind_packets")
    manifest = export_blind_packets(out, suite_ids=args.suites or None)
    print(f"Exported {manifest['total_tasks']} blind tasks across {len(manifest['suites'])} suite(s) to {out}")
    return 0


def cmd_export_hf(args: argparse.Namespace) -> int:
    out = Path(args.output)
    info = export_huggingface_dataset(out, suite_ids=args.suites or None)
    print(json.dumps(info, indent=2))
    return 0


def cmd_export_bio(args: argparse.Namespace) -> int:
    out = Path(args.output)
    summary = export_bio_formats(out)
    print(json.dumps(summary, indent=2))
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


def cmd_aging_longitudinal(args):
    from .simulators.aging_longitudinal import validate

    report = validate()
    if args.html:
        from .simulators.aging_longitudinal_view import render

        page = render(report)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(page, encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_aging_feedback(args):
    from .simulators.aging_feedback import validate

    report = validate()
    if args.html:
        from .simulators.aging_feedback_view import render

        page = render(report)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(page, encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_aging_rna(args):
    from .simulators import aging_rna

    report = aging_rna.validate()
    if args.html:
        from .simulators.aging_rna_view import render

        page = render(report)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(page, encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_aging_validation(args):
    from .simulators.aging_validation import validate

    report = validate()
    if args.html:
        from .simulators.aging_validation_view import render

        page = render(report)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(page, encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_aging(args):
    from .simulators import aging

    if args.rna and args.html:
        raise ValueError("Use aging-rna --html for the RNA comparison report")

    options = {
        "seed": args.seed,
        "arm": args.arm,
        "end_age": args.end_age,
        "steps_per_year": args.steps_per_year,
        "change_age": args.change_age,
        "feedback": args.feedback,
    }
    if (args.injury_age is not None or args.injury_fraction is not None) and not (
        args.injury_organ or args.scenario == "local_injury"
    ):
        raise ValueError(
            "Choose --injury-organ or --scenario local_injury to set injury parameters"
        )
    event = {
        "injury_organ": args.injury_organ,
        "injury_age": 50 if args.injury_age is None else args.injury_age,
        "injury_fraction": 0.15
        if args.injury_fraction is None
        else args.injury_fraction,
    }
    if args.html:
        from .simulators.aging_view import render

        runs = {"baseline": aging.simulate(**options)}
        selected = (
            [args.scenario]
            if args.scenario
            else [
                name
                for name, settings in aging.SCENARIOS.items()
                if args.change_age <= args.end_age
                or settings == aging.SCENARIOS["baseline"]
            ]
        )
        if (
            not args.scenario
            and not args.injury_organ
            and event["injury_age"] > args.end_age
        ):
            selected.remove("local_injury")
        if args.injury_organ or "local_injury" in selected:
            runs["local_injury"] = aging.simulate("local_injury", **options, **event)
        for name in selected:
            if name != "baseline" and name not in runs:
                runs[name] = aging.simulate(name, **options, **event)
        initial = args.scenario
        if initial in (None, "baseline") and args.injury_organ:
            initial = "local_injury"
        elif initial is None and len(runs) == 1:
            # Comparison baselines must not become the selected simulation.
            initial = "baseline"
        if args.feedback != "original":
            for mode in aging.FEEDBACK_MODES:
                if mode != args.feedback:
                    runs[mode + "_baseline"] = aging.simulate(**{**options, "feedback": mode})
        page = render(runs, selected=initial)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(page, encoding="utf-8")
        print(
            json.dumps(
                {"html": str(args.html), "scenarios": list(runs), "scope": aging.SCOPE}
            )
        )
        return 0

    result = aging.simulate(args.scenario or "baseline", **options, **event)
    if args.rna:
        from .simulators.aging_rna import project

        result["rna"] = project(result)
    if not args.full:
        result = aging.summary(result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def cmd_life_course(args):
    from .simulators import virtual_human

    kwargs = {
        "seed": args.seed,
        "protocol": args.protocol,
        "supply_scale": args.supply_scale,
        "catchup": args.catchup,
        "loss": args.loss,
    }
    if args.cohort is not None:
        result = virtual_human.cohort(size=args.cohort, **kwargs)
    else:
        result = virtual_human.simulate(**kwargs)
        if not args.full:
            del result["arms"], result["activation"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def cmd_population(args):
    from .simulators.population import project

    result = project(args.year, seed=args.seed, pairs=args.pairs, use_period_rates=args.use_period_rates)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def cmd_inquiry(args):
    from .challenge.inquiry import serve
    from .challenge.inquiry_audit import TRACKS, reference

    factory, solve = TRACKS[args.track]
    seed = _seed(args)
    if args.reference:
        lab = factory(seed)
        grade = lab.step(reference(lab, solve))
        print(json.dumps(grade, indent=2, allow_nan=False))
        return int(not grade["passed"])
    return serve(seed, sys.stdin, sys.stdout, factory=factory)


def cmd_audit(args: argparse.Namespace) -> int:
    if getattr(args, "aging", False):
        from .simulators.aging_audit import audit

        report = audit()
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(bool(report["failures"]))
    if getattr(args, "population", False):
        from .simulators.population import audit

        print(json.dumps(audit(), indent=2, allow_nan=False))
        return 0
    if getattr(args, "life_course", False):
        from .simulators.virtual_human import validate, validate_panel

        report = validate()
        report["paired_sensitivity"] = validate_panel()
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    if getattr(args, "inquiry", False):
        from .challenge.inquiry_audit import audit_inquiry

        report = audit_inquiry()
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(bool(report["failures"]))
    if args.challenge:
        from .auditor import audit_challenge

        report = audit_challenge()
        print(json.dumps(report, indent=2))
        return int(bool(report["failures"]))
    if getattr(args, "biophysics", False):
        from .challenge.bio_panel import audit_biophysics

        report = audit_biophysics()
        print(json.dumps(report, indent=2))
        return int(bool(report["failures"]))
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
    if args.engine == "aging":
        from .simulators import aging

        out = ({"engine": "aging", "protocols": list(aging.SCENARIOS)} if args.list_protocols
               else aging.simulate(args.protocol or "baseline", seed=args.seed))
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0
    if args.engine == "lifecourse":
        from .simulators.human_body_engine import list_builtin_protocols
        from .simulators.lifecourse import simulate

        out = ({"protocols": list_builtin_protocols()} if args.list_protocols
               else simulate(args.seed, args.protocol or "wildtype_human_aging"))
        print(json.dumps(out, indent=2))
        return 0
    if args.protocol is None:
        args.protocol = {
            "development": "inheritance_to_birth",
            "human_body": "wildtype_human_aging",
        }.get(args.engine, "wildtype_aging")
    if args.engine == "development":
        from .simulators import development_engine as eng

        if args.list_protocols:
            print(json.dumps({"engine": "development", "protocols": eng.list_builtin_protocols()}, indent=2))
            return 0
        out = eng.run_development_experiment(eng.get_builtin_protocol(args.protocol), seed=args.seed)
    elif args.engine == "telomere":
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
    elif args.engine == "ddr":
        from .simulators import ddr_engine as deng

        if args.list_protocols:
            print(json.dumps({"engine": "ddr", "protocols": deng.list_builtin_protocols()}, indent=2))
            return 0
        proto = deng.get_builtin_protocol(args.protocol)
        out = deng.run_ddr_experiment(proto, seed=args.seed)
    elif args.engine == "proteostasis":
        from .simulators import proteostasis_engine as peng

        if args.list_protocols:
            print(json.dumps({"engine": "proteostasis", "protocols": peng.list_builtin_protocols()}, indent=2))
            return 0
        proto = peng.get_builtin_protocol(args.protocol)
        out = peng.run_proteostasis_experiment(proto, seed=args.seed)
    elif args.engine == "organelle_niche_ecm":
        from .simulators import organelle_niche_ecm_engine as oeng

        if args.list_protocols:
            print(json.dumps({"engine": "organelle_niche_ecm", "protocols": oeng.list_builtin_protocols()}, indent=2))
            return 0
        proto = oeng.get_builtin_protocol(args.protocol)
        out = oeng.run_organelle_niche_ecm_experiment(proto, seed=args.seed)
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


def cmd_aging_molecular(_args: argparse.Namespace) -> int:
    from .simulators.aging_molecular import validate

    print(json.dumps(validate(), indent=2, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biotwinbench", description="BioTwinBench multi-scale computational biology benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    from .discovery.cli import configure

    configure(sub)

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
    p_kag.add_argument("--private-split", action="store_true", help="Load hidden gold strictly from a sealed private vault")
    p_kag.set_defaults(func=cmd_export_kaggle)

    p_seal = sub.add_parser("seal", help="Cryptographically seal a suite into a public blind packet, Merkle commitment, and encrypted gold vault")
    p_seal.add_argument("suite", help="Suite ID")
    p_seal.add_argument("-o", "--output", required=True, help="Output sealed bundle directory")
    p_seal.add_argument("--key", default=None, help="Secret key (>=16 chars); prefer --key-env in production")
    p_seal.add_argument("--key-env", default="BTB_SEAL_KEY", help="Environment variable holding the secret key")
    p_seal.add_argument("--reveal-date", default=None, help="Optional planned reveal date (YYYY-MM-DD)")
    p_seal.set_defaults(func=cmd_seal)

    p_vseal = sub.add_parser("verify-sealed", help="Verify Merkle commitment of a sealed bundle (public inputs, plus gold if key given)")
    p_vseal.add_argument("bundle", help="Path to sealed bundle directory")
    p_vseal.add_argument("--key", default=None, help="Optional secret key to also verify encrypted gold vault")
    p_vseal.add_argument("--key-env", default=None, help="Optional environment variable holding the secret key")
    p_vseal.set_defaults(func=cmd_verify_sealed)

    p_gseal = sub.add_parser("grade-sealed", help="Authenticate, decrypt in memory, and grade a submission against a sealed vault")
    p_gseal.add_argument("bundle", help="Path to sealed bundle directory")
    p_gseal.add_argument("submission", help="Path to blind submission JSON")
    p_gseal.add_argument("--key", default=None, help="Secret key")
    p_gseal.add_argument("--key-env", default="BTB_SEAL_KEY", help="Environment variable holding the secret key")
    p_gseal.set_defaults(func=cmd_grade_sealed)

    p_lab = sub.add_parser("lab", help="Run interactive multi-round $10k-budget closed-loop lab discovery episodes")
    p_lab.add_argument("lab_cmd", choices=["list", "catalog", "run-reference", "run-naive", "live-baselines"], help="Lab command")
    p_lab.add_argument("--episode", default="ep01_telomere_rescue_epistasis", help="Lab episode ID")
    p_lab.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_lab.set_defaults(func=cmd_lab)

    p_ins = sub.add_parser("export-inspect", help="Export a suite as a UK AISI Inspect / Harbor evaluation script")
    p_ins.add_argument("suite", help="Suite ID")
    p_ins.add_argument("-o", "--output", required=True, help="Output .py file path")
    p_ins.set_defaults(func=cmd_export_inspect)

    p_blind = sub.add_parser("export-blind", help="Export gold-stripped blind task packets for frontier model evaluation")
    p_blind.add_argument("-o", "--output", help="Output directory (required for challenges)")
    p_blind.add_argument("--suites", nargs="*", help="Optional subset of suite IDs")
    _seed_options(p_blind, required=False)
    p_blind.set_defaults(func=cmd_export_blind)

    p_hf = sub.add_parser("export-hf", help="Export Hugging Face Datasets JSONL + Dataset Card + lm-evaluation-harness YAML")
    p_hf.add_argument("-o", "--output", default="exports/huggingface", help="Output directory")
    p_hf.add_argument("--suites", nargs="*", help="Optional subset of suite IDs")
    p_hf.set_defaults(func=cmd_export_hf)

    p_bio = sub.add_parser("export-bio", help="Export native bioinformatics formats (.vcf, .pdb, .fastq, .sbml)")
    p_bio.add_argument("-o", "--output", default="exports/bio_formats", help="Output directory")
    p_bio.set_defaults(func=cmd_export_bio)

    p_challenge = sub.add_parser("grade-challenge", help="Regenerate private gold and grade a seed-bound submission")
    p_challenge.add_argument("submission")
    p_challenge.add_argument("--suites", nargs="+")
    _seed_options(p_challenge)
    p_challenge.set_defaults(func=cmd_grade_challenge)

    p_active = sub.add_parser("experiment", help="Operator-only budgeted experiment over JSON lines")
    p_active.add_argument("family", choices=["pol_x8", "telo_x8", "ont_x"])
    _seed_options(p_active)
    p_active.set_defaults(func=cmd_experiment)

    from .challenge.twin_v2 import configure as configure_twin

    configure_twin(sub.add_parser("twin-v2", help="Replay BioTwinBench 2.0 forecasting scores"))
    from .challenge.visit import configure as configure_visit

    configure_visit(sub.add_parser("visit", help="Run the physical simulator or replay all ten forecast tests"))
    from .challenge.personal import configure as configure_personal

    configure_personal(sub.add_parser("personal", help="Replay the previous nine tests or test an individual-change forecast"))

    from .challenge.transfer import configure as configure_transfer

    configure_transfer(sub.add_parser("transfer", help="Replay the six Transfer tests or try a local forecast"))

    from .challenge.linked import configure as configure_linked

    configure_linked(sub.add_parser("linked", help="Replay BioTwinBench 2.1 follow-up and overall scores"))

    from .challenge.overall import configure as configure_overall

    configure_overall(sub.add_parser("overall", help="Replay the 200-task BioTwinBench leaderboard"))

    from .challenge.function_trial import command as function_trial

    p_function = sub.add_parser("aging-function", help="Replay organ function predictions across survey cycles")
    p_function.add_argument("--archive", type=Path, default=Path("evals/aging_function"))
    mode = p_function.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify held-out scores and diagnostics")
    mode.add_argument("--write-reports", action="store_true", help="Rebuild the archived reports")
    mode.add_argument("--submission", type=Path, help="Score a local set of coefficients")
    p_function.set_defaults(func=function_trial)

    from .challenge.muscle_trial import command as muscle

    p_muscle = sub.add_parser("aging-muscle", help="Compare recovery of size and strength across human studies")
    p_muscle.add_argument("--archive", type=Path, default=Path("evals/aging_muscle"))
    mode = p_muscle.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Replay the locked programs, controls and reports")
    mode.add_argument("--write-reports", action="store_true", help="Rebuild the archived reports")
    mode.add_argument("--submission", type=Path, help="Evaluate a local muscle program")
    mode.add_argument("--case", type=Path, help="Simulate daily recovery for a JSON case without the archive")
    p_muscle.set_defaults(func=muscle)

    p_molecular = sub.add_parser("aging-molecular", help="Test molecular assumptions against human group contrasts")
    p_molecular.set_defaults(func=cmd_aging_molecular)

    from .challenge.aging_passages import command as passages

    p_passages = sub.add_parser("aging-passages", help="Replay fibroblast models against later images and assays")
    p_passages.add_argument("--archive", type=Path, default=Path("evals/aging_passages"))
    mode = p_passages.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify all programs, scores and reports")
    mode.add_argument("--write-reports", action="store_true", help="Rebuild results from locked entries and data")
    mode.add_argument("--submission", type=Path, help="Score one local JSON program")
    mode.add_argument("--trajectory", type=Path, help="Run a JSON program without reading test outcomes")
    p_passages.set_defaults(func=passages)

    from .challenge.aging_simulation import command as simulation_pilot

    p_pilot = sub.add_parser("aging-simulation", help="Score executable aging equations against the retired human panel")
    p_pilot.add_argument("--archive", type=Path, default=Path("evals/aging_simulation_v1"))
    mode = p_pilot.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Replay and verify the leaderboard and every prediction")
    mode.add_argument("--write-reports", action="store_true", help="Rebuild the three reports in the archive")
    mode.add_argument("--submission", type=Path, help="Evaluate one local JSON program without altering the archive")
    mode.add_argument("--trajectory", type=Path, help="Run one program and export annual tissue states and daily volume recovery as JSON")
    p_pilot.set_defaults(func=simulation_pilot)

    from .challenge.aging_leaderboard import command as recovery_leaderboard

    p_board = sub.add_parser("aging-leaderboard", help="Replay a retired tissue recovery round (round 3 by default)")
    p_board.add_argument(
        "--archive", type=Path, default=Path("evals/aging_recovery_v3"),
        help="Defaults to %(default)s for round 3. Use evals/aging_recovery_v2 for round 2 "
             "or evals/aging_recovery for round 1.",
    )
    p_board.add_argument("--check", action="store_true", help="Require the saved report and scores to match")
    p_board.add_argument("--regenerate", action="store_true", help="Resimulate all cases from the retired seed")
    p_board.add_argument("--workers", type=int, choices=range(1, 9), default=1, help="Workers for regeneration")
    p_board.add_argument("--json-out", type=Path)
    p_board.add_argument("--md-out", type=Path)
    p_board.add_argument("--html", type=Path, help="Write a self-contained interactive leaderboard")
    p_board.set_defaults(func=recovery_leaderboard)

    p_longitudinal = sub.add_parser("aging-longitudinal", help="Compare recovery and senescence with repeated human measurements")
    p_longitudinal.add_argument("--html", type=Path, help="Write a self-contained report of the longitudinal comparisons")
    p_longitudinal.set_defaults(func=cmd_aging_longitudinal)

    p_feedback = sub.add_parser("aging-feedback", help="Compare tissue feedback loops against human measurements")
    p_feedback.add_argument("--html", type=Path, help="Write a self-contained comparison of feedback modes and age")
    p_feedback.set_defaults(func=cmd_aging_feedback)

    p_rna = sub.add_parser("aging-rna", help="Test tissue RNA readouts against held-out GTEx donor groups")
    p_rna.add_argument("--html", type=Path, help="Write a self-contained tissue and age comparison")
    p_rna.set_defaults(func=cmd_aging_rna)

    p_evidence = sub.add_parser("aging-validation", help="Compare organ and senescence profiles with human measurements")
    p_evidence.add_argument("--html", type=Path, help="Write a self-contained interactive report")
    p_evidence.set_defaults(func=cmd_aging_validation)

    p_lb = sub.add_parser("leaderboard", help="Grade blind model runs and build leaderboard JSON/Markdown")
    p_lb.add_argument("--runs-dir", default="evals/runs", help="Directory containing per-model run subdirectories")
    p_lb.add_argument("--json-out", default="evals/leaderboard.json", help="Output JSON leaderboard path")
    p_lb.add_argument("--md-out", default="evals/LEADERBOARD.md", help="Output Markdown leaderboard path")
    p_lb.set_defaults(func=cmd_leaderboard)

    p_aud = sub.add_parser("audit", help="Run automated difficulty, leakage, and trivial-heuristic resistance audit")
    p_aud.add_argument("--json", action="store_true", help="Emit JSON audit report")
    audit_mode = p_aud.add_mutually_exclusive_group()
    audit_mode.add_argument("--challenge", action="store_true", help="Run all procedural controls on 50 seeds")
    audit_mode.add_argument("--biophysics", action="store_true", help="Run the 50-seed biophysics-3 calibration audit")
    audit_mode.add_argument("--aging", action="store_true", help="Check tissue dynamics, recovery and marker comparisons")
    audit_mode.add_argument("--life-course", action="store_true", help="Compare paired trajectories to population tables")
    audit_mode.add_argument("--inquiry", action="store_true", help="Test all inquiry tracks with 50 episode seeds")
    audit_mode.add_argument("--population", action="store_true", help="Backtest population survival for 2020–2024 and compare 2018–2019 separately")
    p_aud.set_defaults(func=cmd_audit)

    p_pop = sub.add_parser("population", help="Forecast U.S. period survival at ages 20 to 100")
    p_pop.add_argument("--year", required=True, type=int, help="Target year 2018 to 2027")
    p_pop.add_argument("--seed", default=0, type=int)
    p_pop.add_argument("--pairs", default=32, type=int)
    p_pop.add_argument("--use-period-rates", action="store_true", help="Reconstruct using same-year death rates, 2020 to 2024")
    p_pop.set_defaults(func=cmd_population)

    p_inq = sub.add_parser("inquiry", help="Discover a synthetic response rule over a budgeted JSON-lines session")
    _seed_options(p_inq)
    p_inq.add_argument("--track", choices=["inquiry-1", "inquiry-2", "inquiry-3", "inquiry-4", "inquiry-5"], default="inquiry-4")
    p_inq.add_argument("--reference", action="store_true", help="Run the public-input reference and print its grade")
    p_inq.set_defaults(func=cmd_inquiry)

    from .simulators.aging import FEEDBACK_MODES, PROFILES, SCENARIOS

    p_age = sub.add_parser("aging", help="Simulate cellular senescence and whole-body aging")
    p_age.add_argument("--feedback", choices=FEEDBACK_MODES, default="original", help="Experimental immune workload and replication feedback from age 20, default original")
    p_age.add_argument("--scenario", choices=SCENARIOS, help="Default baseline in JSON, all scenarios in HTML")
    p_age.add_argument("--seed", type=int, default=42, help="Developmental seed, default 42")
    p_age.add_argument("--arm", choices=("original", "reciprocal"), default="original", help="Developmental arm, default original")
    p_age.add_argument("--end-age", type=int, default=100, help="Final age 20 to 115 inclusive, default 100")
    p_age.add_argument("--steps-per-year", type=int, choices=(6, 12, 24, 48), default=12, help="Integration steps, default 12")
    p_age.add_argument("--change-age", type=int, default=50, help="Age when mechanism changes take effect, default 50")
    p_age.add_argument("--injury-organ", choices=PROFILES, help="Add a single local injury to the selected scenario")
    p_age.add_argument("--injury-age", type=int, help="Injury age, default 50")
    p_age.add_argument("--injury-fraction", type=float, help="Fraction of functioning sites affected, default 0.15")
    p_age.add_argument("--rna", action="store_true", help="Include GTEx-calibrated RNA changes for ages 20–69 in uninjured baseline JSON")
    output = p_age.add_mutually_exclusive_group()
    output.add_argument("--full", action="store_true", help="Include annual states and fluxes")
    output.add_argument("--html", type=Path, help="Write an offline comparison with an uninjured baseline")
    p_age.set_defaults(func=cmd_aging)

    p_life = sub.add_parser("life-course", help="Synthetic paired trajectories from activation through aging")
    p_life.add_argument("--seed", type=int, default=42)
    p_life.add_argument("--protocol", default="wildtype_human_aging", help="Built-in adult protocol")
    p_life.add_argument("--supply-scale", type=float, default=1.0)
    p_life.add_argument("--catchup", type=float, default=0.08)
    p_life.add_argument("--loss", type=float, default=0.045)
    view = p_life.add_mutually_exclusive_group()
    view.add_argument("--full", action="store_true", help="Include daily and annual records")
    view.add_argument("--cohort", type=int, metavar="N", help="Summarize N paired draws, 1 to 256")
    p_life.set_defaults(func=cmd_life_course)

    p_sim = sub.add_parser("simulate", help="Run full-lifecycle telomere, polymerase, DDR, proteostasis, organelle/niche/ECM, coupled, development, lifecourse, aging or 10-organ human-body protocols")
    p_sim.add_argument("--engine", choices=["telomere", "polymerase", "ddr", "proteostasis", "organelle_niche_ecm", "coupled", "human_body", "development", "lifecourse", "aging"], required=True, help="Biophysical simulation engine")
    p_sim.add_argument("--list-protocols", action="store_true", help="List built-in classic & novel-theory protocols")
    p_sim.add_argument("--protocol", help="Protocol name to run")
    p_sim.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_sim.set_defaults(func=cmd_simulate)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
