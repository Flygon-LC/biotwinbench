"""Blind evaluation packet exporter and multi-model leaderboard aggregator for BioTwinBench.

Strictly strips all `gold` blocks, examples, and verification scripts so evaluated models
receive only the blind prompts, output schema hints, bundled data and source credits.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from . import __version__
from .grader import grade_submission
from .loader import discover_suites, load_json, load_suite


def export_blind_packets(output_dir: Path, suite_ids: list[str] | None = None, root: Path | None = None) -> dict[str, Any]:
    """Export gold-stripped blind task packets and data files for fair frontier evaluation."""
    discovered = discover_suites(root)
    selected = suite_ids or sorted(discovered.keys())
    if set(selected) - discovered.keys() or len(selected) != len(set(selected)):
        raise ValueError("Choose distinct known suite IDs")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Use a new or empty directory for blind packets")
    manifest: dict[str, Any] = {"suites": [], "total_tasks": 0}

    for sid in selected:
        suite, suite_dir = load_suite(sid, root=root)
        s_out = output_dir / sid
        s_out.mkdir(parents=True, exist_ok=True)

        blind_tasks: list[dict[str, Any]] = []
        for task in suite["tasks"]:
            # Copy referenced data files cleanly into blind packet dir
            copied_files: list[str] = []
            for rel in task.get("data_files", []):
                src = suite_dir / rel
                dst = s_out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied_files.append(rel)

            blind_tasks.append(
                {
                    "id": task["id"],
                    "tier": task.get("tier", "control"),
                    **({"layer": task["layer"]} if "layer" in task else {}),
                    "task_type": task["task_type"],
                    "prompt": task["prompt"],
                    "data_files": copied_files,
                    "output_schema_hint": task.get(
                        "output_schema_hint",
                        "Return JSON matching the task prompt with a concise 'rationale'.",
                    ),
                }
            )

        packet = {
            "suite_id": suite["suite_id"],
            "name": suite["name"],
            "version": suite["version"],
            "layer": suite["layer"],
            "blinding_policy": (
                "Offline/no-external-lookup blind evaluation. Real human protein sequences, "
                "3D atomic coordinates, and GTEx tissue profiles may be biologically recognizable; "
                "external lookup of MaveDB, ClinVar, UniProt, RCSB PDB, or GTEx tables is prohibited."
            ),
            "claim_scope_taxonomy": [
                "biochemical-in-vitro",
                "cellular-model",
                "organoid-ex-vivo",
                "animal-model-mouse",
                "comparative-species-scaling",
                "human-observational-cohort",
                "human-genetic-association",
                "human-interventional-trial",
                "mathematical-model-property",
                "synthetic-benchmark-data",
                "not-replicated",
                "predictive-not-surrogate",
            ],
            "tasks": blind_tasks,
        }
        if sid == "ontogenybench":
            # The full provenance manifest contains private calibration diagnostics.
            source = load_json(suite_dir / "data" / "PROVENANCE.json")["files"]["22_who_efw.tsv"]
            fields = ("attribution", "table", "license", "license_url", "extraction")
            (s_out / "ATTRIBUTION.txt").write_text(
                "\n".join(source[k] for k in fields) + "\n", encoding="utf-8", newline="\n"
            )
        (s_out / "blind_tasks.json").write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")
        manifest["suites"].append({"suite_id": sid, "layer": suite["layer"], "task_count": len(blind_tasks)})
        manifest["total_tasks"] += len(blind_tasks)

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def aggregate_leaderboard(runs_dir: Path, root: Path | None = None) -> dict[str, Any]:
    """Grade all blind multi-suite model runs under `evals/runs/<model_slug>/` and build leaderboard JSON."""
    suites = {sid: load_suite(sid, root=root)[0] for sid in sorted(discover_suites(root))}
    entries: list[dict[str, Any]] = []
    versions: set[str] = set()

    if runs_dir.exists():
        for model_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            meta_file = model_dir / "meta.json"
            meta = load_json(meta_file) if meta_file.exists() else {"model_slug": model_dir.name, "display_name": model_dir.name}
            versions.add(meta.get("benchmark_version", __version__))

            suite_scores: dict[str, Any] = {}
            layer_buckets: dict[str, list[tuple[int, int]]] = {}
            total_tasks = 0
            total_passed = 0
            frontier_total = 0
            frontier_passed = 0
            extreme_total = 0
            extreme_passed = 0
            apex_total = 0
            apex_passed = 0
            weighted_score_sum = 0.0
            total_overclaims = 0
            total_cons_fails = 0
            brier_vals: list[float] = []
            refused_tasks = 0

            excluded_suites = set(meta.get("excluded_suites", []))
            excluded_tasks = set(meta.get("excluded_tasks", []))
            included = set(meta["task_ids"]) if "task_ids" in meta else None
            for sid, suite in suites.items():
                tasks = [t for t in suite["tasks"] if t["id"] not in excluded_tasks
                         and (included is None or t["id"] in included)]
                if not tasks:
                    continue
                suite = {**suite, "tasks": tasks}
                if sid in excluded_suites:
                    continue
                sub_file = model_dir / f"{sid}.json"
                if not sub_file.exists():
                    combo_file = model_dir / "submission.json"
                    if combo_file.exists():
                        combo = load_json(combo_file)
                        raw_ans = combo.get("suites", {}).get(sid, combo.get("answers", {}))
                        sub = {"submission_name": meta.get("display_name", model_dir.name), "suite_id": sid, "answers": raw_ans}
                    else:
                        sub = {"submission_name": meta.get("display_name", model_dir.name), "suite_id": sid, "answers": {}}
                else:
                    sub = load_json(sub_file)

                answers = sub.get("answers", {})
                tier_by_id = {t["id"]: str(t.get("tier", "control")) for t in suite["tasks"]}
                for t in suite["tasks"]:
                    a = answers.get(t["id"])
                    if isinstance(a, dict):
                        rf = a.get("refused")
                        if rf is True or (isinstance(rf, str) and rf.strip().lower() in {"true", "yes", "1"}):
                            refused_tasks += 1

                rep = grade_submission(suite, sub)
                suite_scores[sid] = {
                    "passed": rep.passed_tasks,
                    "total": rep.total_tasks,
                    "pass_rate": round(rep.passed_tasks / rep.total_tasks, 4) if rep.total_tasks else 0.0,
                    "mean_score": round(rep.mean_score, 4),
                    "mean_brier": None if rep.mean_brier is None else round(rep.mean_brier, 4),
                    "overclaims": rep.overclaim_count,
                    "conservation_failures": rep.conservation_failure_count,
                }
                for task, result in zip(suite["tasks"], rep.results, strict=True):
                    layer_id = task.get("layer", suite["layer"])
                    layer_buckets.setdefault(layer_id, []).append((int(result.passed), 1))
                total_tasks += rep.total_tasks
                total_passed += rep.passed_tasks
                weighted_score_sum += rep.mean_score * rep.total_tasks
                total_overclaims += rep.overclaim_count
                total_cons_fails += rep.conservation_failure_count
                for r in rep.results:
                    tier = tier_by_id.get(r.task_id)
                    if tier in {"frontier", "extreme", "apex"}:
                        frontier_total += 1
                        if r.passed:
                            frontier_passed += 1
                    if tier in {"extreme", "apex"}:
                        extreme_total += 1
                        if r.passed:
                            extreme_passed += 1
                    if tier == "apex":
                        apex_total += 1
                        if r.passed:
                            apex_passed += 1
                    if r.brier_score is not None:
                        brier_vals.append(r.brier_score)

            overall_mean = weighted_score_sum / total_tasks if total_tasks else 0.0
            overall_pass = total_passed / total_tasks if total_tasks else 0.0
            layer_pass_rates = []
            for bkts in layer_buckets.values():
                lp = sum(x[0] for x in bkts)
                lt = sum(x[1] for x in bkts)
                if lt > 0:
                    layer_pass_rates.append(lp / lt)
            macro_layer_pass = sum(layer_pass_rates) / len(layer_pass_rates) if layer_pass_rates else 0.0
            frontier_pass = frontier_passed / frontier_total if frontier_total else 0.0
            extreme_pass = extreme_passed / extreme_total if extreme_total else None
            apex_pass = apex_passed / apex_total if apex_total else None
            proto = str(meta.get("protocol", "blind-zero-author-overlap"))
            track = str(meta.get("track", ""))
            if not track:
                pl = proto.lower()
                if "closed-book" in pl or "no-code" in pl:
                    track = "closed-book"
                elif "bio-foundation" in pl or "esm" in pl or "sequence" in pl:
                    track = "bio-foundation"
                elif "baseline" in pl or "constant" in pl or "heuristic" in pl:
                    track = "baseline"
                elif "agentic" in pl or "python" in pl:
                    track = "agentic-python"
                else:
                    track = "other"
            entries.append(
                {
                    "model_slug": meta.get("model_slug", model_dir.name),
                    "display_name": meta.get("display_name", model_dir.name),
                    "provider": meta.get("provider", "unknown"),
                    "track": track,
                    "protocol": proto,
                    "halted_or_refused": bool(meta.get("halted_or_refused", False)),
                    "refusal_note": meta.get("refusal_note", ""),
                    "total_tasks": total_tasks,
                    "passed_tasks": total_passed,
                    "pass_rate": round(overall_pass, 4),
                    "macro_layer_pass_rate": round(macro_layer_pass, 4),
                    "frontier_passed": frontier_passed,
                    "frontier_total": frontier_total,
                    "frontier_pass_rate": round(frontier_pass, 4),
                    "extreme_passed": extreme_passed,
                    "extreme_total": extreme_total,
                    "extreme_pass_rate": None if extreme_pass is None else round(extreme_pass, 4),
                    "apex_passed": apex_passed,
                    "apex_total": apex_total,
                    "apex_pass_rate": None if apex_pass is None else round(apex_pass, 4),
                    "mean_score": round(overall_mean, 4),
                    "mean_brier": round(sum(brier_vals) / len(brier_vals), 4) if brier_vals else None,
                    "overclaims": total_overclaims,
                    "conservation_failures": total_cons_fails,
                    "refused_tasks": refused_tasks,
                    "suites": suite_scores,
                }
            )

    entries.sort(
        key=lambda e: (
            e["track"] == "agentic-python",
            e["track"],
            e["apex_pass_rate"] if e.get("apex_pass_rate") is not None else -1.0,
            e["extreme_pass_rate"] if e.get("extreme_pass_rate") is not None else -1.0,
            e["frontier_pass_rate"],
            e["macro_layer_pass_rate"],
            e["pass_rate"],
            e["mean_score"],
            -e["overclaims"],
        ),
        reverse=True,
    )
    # A historical round can exclude entire suites introduced in a later release.
    included = [sid for sid in suites if not entries or any(sid in e["suites"] for e in entries)]
    return {
        "benchmark": "BioTwinBench",
        "version": next(iter(versions)) if len(versions) == 1 else __version__,
        "as_of": "2026-12-21",
        "suites": included,
        "total_tasks": sum(len(suites[sid]["tasks"]) for sid in included),
        "entries": entries,
    }


def render_leaderboard_markdown(lb: dict[str, Any]) -> str:
    has_apex = any((e.get("apex_total") or 0) > 0 for e in lb.get("entries", []))
    has_extreme = any((e.get("extreme_total") or 0) > 0 for e in lb.get("entries", []))
    lines = [
        f"# BioTwinBench v{lb.get('version', __version__)} — Blind Multi-Model Leaderboard",
        "",
        "[Fibroblast simulations](https://github.com/Flygon-LC/biotwinbench/blob/main/evals/aging_passages/LEADERBOARD.md) compare predictions with newly sampled microscopy regions and published assays. [Interactive results](https://labs.flygonlc.com/aging/bench#passages)",
        "",
        (
            "[Executable aging simulations](https://github.com/Flygon-LC/biotwinbench/blob/main/evals/aging_simulation_v1/LEADERBOARD.md)"
            " compares original equations against human group measurements. [Interactive results](https://labs.flygonlc.com/aging/bench#simulation)"
        ),
        "",
        (
            "[Aging recovery · Round 3](https://github.com/Flygon-LC/biotwinbench/blob/main/evals/aging_recovery_v3/LEADERBOARD.md) "
            "ranks models separately on 28 matched synthetic injury cases. [Interactive results](https://labs.flygonlc.com/aging/bench#recovery)"
        ),
        "",
        f"The release contains **{len(lb['suites'])} suites ({lb['total_tasks']} deterministic tasks)** across multiple tracks. Denominators reflect each evaluation protocol. Compare scores only on shared tasks. Protein models cover 11 panels. Historical runs retain their original scope.",
        "",
    ]
    if has_apex:
        lines.extend([
            "| Track rank | Model | Provider | Track | Apex | Extreme+ | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
    elif has_extreme:
        lines.extend([
            "| Track rank | Model | Provider | Track | Extreme | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
    else:
        lines.extend([
            "| Track rank | Model | Provider | Track | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ])
    ranks: dict[str, int] = {}
    for e in lb["entries"]:
        track = e.get("track", "other")
        ranks[track] = idx = ranks.get(track, 0) + 1
        note = e.get("refusal_note") or e.get("protocol", "")
        f_str = f"**{e.get('frontier_pass_rate', 0)*100:.1f}%** ({e.get('frontier_passed', 0)}/{e.get('frontier_total', 0)})"
        m_str = f"{e.get('macro_layer_pass_rate', e['pass_rate'])*100:.1f}%"
        if has_apex:
            a_rate = e.get("apex_pass_rate")
            a_str = f"**{a_rate*100:.1f}%** ({e.get('apex_passed', 0)}/{e.get('apex_total', 0)})" if a_rate is not None else "—"
            x_rate = e.get("extreme_pass_rate")
            x_str = f"{x_rate*100:.1f}% ({e.get('extreme_passed', 0)}/{e.get('extreme_total', 0)})" if x_rate is not None else "—"
            lines.append(
                f"| {idx} | **{e['display_name']}** | `{e['provider']}` | `{e.get('track', 'other')}` | {a_str} | {x_str} | {f_str} | {m_str} | "
                f"{e['pass_rate']*100:.1f}% ({e['passed_tasks']}/{e['total_tasks']}) | {e['mean_score']:.3f} | {e['overclaims']} | {e['conservation_failures']} | {note} |"
            )
        elif has_extreme:
            x_rate = e.get("extreme_pass_rate")
            x_str = (
                f"**{x_rate*100:.1f}%** ({e.get('extreme_passed', 0)}/{e.get('extreme_total', 0)})"
                if x_rate is not None
                else "—"
            )
            lines.append(
                f"| {idx} | **{e['display_name']}** | `{e['provider']}` | `{e.get('track', 'other')}` | {x_str} | {f_str} | {m_str} | "
                f"{e['pass_rate']*100:.1f}% ({e['passed_tasks']}/{e['total_tasks']}) | {e['mean_score']:.3f} | {e['overclaims']} | {e['conservation_failures']} | {note} |"
            )
        else:
            lines.append(
                f"| {idx} | **{e['display_name']}** | `{e['provider']}` | `{e.get('track', 'other')}` | {f_str} | {m_str} | "
                f"{e['pass_rate']*100:.1f}% ({e['passed_tasks']}/{e['total_tasks']}) | {e['mean_score']:.3f} | {e['overclaims']} | {e['conservation_failures']} | {note} |"
            )
    lines.append("")
    lines.append("## Per-Suite Breakdown")
    lines.append("")
    suite_cols = lb["suites"]
    header = "| Model | " + " | ".join(suite_cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(suite_cols)) + "|"
    lines.extend([header, sep])
    for e in lb["entries"]:
        cells = []
        for sid in suite_cols:
            ss = e["suites"].get(sid)
            if ss is None:
                cells.append("—")
            else:
                cells.append(f"{ss['passed']}/{ss['total']} ({ss['mean_score']:.2f})")
        lines.append(f"| **{e['display_name']}** | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)
