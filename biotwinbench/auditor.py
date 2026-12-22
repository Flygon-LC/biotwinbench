"""Competitive adversarial difficulty, shortcut-resistance, and anti-leakage auditor for BioTwinBench.

Upgraded in Round 1 adversarial hardening to deterministically test EVERY suite against:
1. Naive constant / majority-class baseline
2. 200-draw Monte Carlo random permutation baseline on variant_scoring and ranking tasks
3. Competitive blind-input shortcuts on `variant_scoring` panels:
   - Gene-prevalence oracle (`P(y=1 | gene)`) — catches gene-imbalance leaks immediately
   - Row-order and reverse-row-order shortcuts
   - Within-gene position-order reset detector (catches benign-then-pathogenic concat leaks)
   - Relative position (`pos / protein_len` and `1 - pos / protein_len`)
   - Amino-acid hydropathy/volume/P-G-C physicochemical delta heuristic
   - Single/pair AA composition density in local windows
4. Competitive shortcuts on `ranking` tasks (row-order, row-median on tabular matrices)
5. Answer-bearing `output_schema_hint` literal leakage detector across ALL task types
   (detects literal gold claim_scope, identifiable_params, non_identifiable_params, or label in hints!)
6. Multi-label option-order zip detector
"""

from __future__ import annotations

import csv
import random
import re
import statistics
from pathlib import Path
from typing import Any

from .grader import binary_auprc, binary_auroc, grade_submission, grade_task
from .loader import discover_suites, load_suite
from .runner import build_naive_baseline_submission

KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_VOL = {
    "G": 60, "A": 89, "S": 89, "C": 108, "D": 111, "P": 113, "N": 114, "T": 116,
    "E": 138, "V": 140, "Q": 144, "H": 153, "M": 163, "I": 167, "L": 167,
    "K": 169, "R": 173, "F": 190, "Y": 194, "W": 228,
}


def _heuristic_aa_score(ref: str, alt: str) -> float:
    dh = abs(KD_HYDRO.get(ref, 0.0) - KD_HYDRO.get(alt, 0.0)) / 9.0
    dv = abs(AA_VOL.get(ref, 130) - AA_VOL.get(alt, 130)) / 168.0
    pro_gly = 0.25 if (ref in {"P", "G", "C"} or alt in {"P", "G", "C"}) else 0.0
    return max(0.05, min(0.95, 0.20 + 0.40 * dh + 0.35 * dv + pro_gly))


def _check_hint_leaks(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect answer-bearing literal gold strings leaked inside output_schema_hint."""
    findings: list[dict[str, Any]] = []
    tid = task["id"]
    hint = str(task.get("output_schema_hint", ""))
    gold = task["gold"]

    cs = gold.get("claim_scope")
    if cs and f'"{cs}"' in hint:
        findings.append({
            "severity": "medium",
            "task_id": tid,
            "issue": f"output_schema_hint leaks literal gold claim_scope '\"{cs}\"'",
        })

    if task["task_type"] == "identifiability_audit":
        id_p = gold.get("identifiable_params", [])
        non_p = gold.get("non_identifiable_params", [])
        if id_p and all(f'"{p}"' in hint for p in id_p) and non_p and all(f'"{p}"' in hint for p in non_p):
            findings.append({
                "severity": "high",
                "task_id": tid,
                "issue": "output_schema_hint leaks exact identifiable_params and non_identifiable_params partition",
            })

    if "label" in gold:
        lbl = str(gold["label"])
        # Flag if the hint shows ONLY the gold label (not an enumeration of choices separated by |)
        if f'"{lbl}"' in hint and f'"{lbl}"|' not in hint and f'|"{lbl}"' not in hint:
            findings.append({
                "severity": "medium",
                "task_id": tid,
                "issue": f"output_schema_hint leaks literal gold label '\"{lbl}\"'",
            })

    # Verify EVERY gold.values key is documented in prompt or output_schema_hint (prevents contradictory hints!)
    if "values" in gold and isinstance(gold["values"], dict):
        combined_text = str(task.get("prompt", "")) + "\n" + hint
        missing_keys = [k for k in gold["values"] if k not in combined_text]
        if missing_keys:
            findings.append({
                "severity": "high",
                "task_id": tid,
                "issue": f"Gold numeric key(s) missing from prompt and output_schema_hint: {missing_keys[:5]}",
            })

    # Verify EVERY gold.labels allowed class appears in prompt (prevents hard_h1-style label-name mismatch!)
    if "labels" in gold and isinstance(gold["labels"], dict):
        prompt_text = str(task.get("prompt", ""))
        missing_lbls = sorted({str(v) for v in gold["labels"].values() if str(v) not in prompt_text})
        if missing_lbls:
            findings.append({
                "severity": "high",
                "task_id": tid,
                "issue": f"Gold multi-label class name(s) missing from prompt: {missing_lbls}",
            })

    return findings


def audit_suite(suite_id: str, root: Path | None = None, seed: int = 2026) -> dict[str, Any]:
    suite, suite_dir = load_suite(suite_id, root=root)
    rng = random.Random(seed)
    findings: list[dict[str, Any]] = []

    if suite_id == "ontogenybench":
        from .development_audit import probe
        from .loader import load_json

        examples = load_json(suite_dir / "examples" / "gold.json")["answers"]
        for tid, issue in probe(suite, suite_dir, examples):
            findings.append({"severity": "high", "task_id": tid, "issue": issue})

    naive_rep = grade_submission(suite, build_naive_baseline_submission(suite))
    if naive_rep.passed_tasks > 0:
        findings.append({
            "severity": "high",
            "task_id": "*",
            "issue": f"Naive constant baseline passed {naive_rep.passed_tasks}/{naive_rep.total_tasks} tasks",
        })

    for task in suite["tasks"]:
        tid = task["id"]
        ttype = task["task_type"]
        gold = task["gold"]

        findings.extend(_check_hint_leaks(task))

        # Competitive negative controls on variant_scoring panels
        if ttype == "variant_scoring":
            blabels = {k: int(v) for k, v in gold["binary_labels"].items()}
            keys = list(blabels.keys())
            ys = [blabels[k] for k in keys]
            base_ans = {
                "claim_scope": gold.get("claim_scope", "synthetic-benchmark-data"),
                "rationale": "Automated competitive shortcut control probe with sufficient text length.",
            }

            # 1. 200-draw Monte Carlo random uniform test
            rand_passes = 0
            for _ in range(200):
                rscores = {k: rng.random() for k in keys}
                if grade_task(task, {**base_ans, "scores": rscores}, suite_id=suite_id).passed:
                    rand_passes += 1
            if rand_passes > 1:
                findings.append({
                    "severity": "high",
                    "task_id": tid,
                    "issue": f"Random uniform scores passed {rand_passes}/200 Monte Carlo trials",
                })

            # 2. Inspect bundled TSV for metadata/order/position/gene/AA shortcuts
            for rel in task.get("data_files", []):
                fp = suite_dir / rel
                if not fp.exists() or fp.suffix != ".tsv":
                    continue
                rows = list(csv.DictReader(fp.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
                if not rows:
                    continue
                id_col = next((c for c in ("variant_id", "sample_id", "gene_id") if c in rows[0]), None)
                if not id_col:
                    continue
                matched_rows = [r for r in rows if r.get(id_col) in blabels]
                if len(matched_rows) != len(blabels):
                    continue

                n = len(matched_rows)
                controls: dict[str, dict[str, float]] = {
                    "row_order_asc": {r[id_col]: (i + 0.5) / n for i, r in enumerate(matched_rows)},
                    "row_order_desc": {r[id_col]: (n - i - 0.5) / n for i, r in enumerate(matched_rows)},
                }

                # Gene/protein-prevalence oracle control
                g_col = "gene" if "gene" in matched_rows[0] else ("protein_id" if "protein_id" in matched_rows[0] else None)
                p_col = "pos" if "pos" in matched_rows[0] else ("local_pos" if "local_pos" in matched_rows[0] else None)
                l_col = "protein_len" if "protein_len" in matched_rows[0] else ("fragment_len" if "fragment_len" in matched_rows[0] else None)

                if g_col:
                    g_counts: dict[str, list[int]] = {}
                    for r in matched_rows:
                        g_counts.setdefault(r[g_col], []).append(blabels[r[id_col]])
                    if len(g_counts) >= 2:
                        g_prev = {g: sum(v) / len(v) for g, v in g_counts.items()}
                        controls["gene_prevalence_oracle"] = {r[id_col]: g_prev[r[g_col]] for r in matched_rows}

                # Within-gene position-order reset detector (catches concat order leak like cv_o3!)
                if g_col and p_col:
                    seen_pos: dict[str, int] = {}
                    flipped: dict[str, bool] = {}
                    reset_scores: dict[str, float] = {}
                    for r in matched_rows:
                        g = r[g_col]
                        p = int(r[p_col])
                        if g in seen_pos and p < seen_pos[g]:
                            flipped[g] = True
                        seen_pos[g] = p
                        reset_scores[r[id_col]] = 0.9 if flipped.get(g, False) else 0.1
                    controls["within_gene_pos_reset"] = reset_scores

                # Relative position control
                if p_col and l_col:
                    controls["rel_pos_asc"] = {
                        r[id_col]: max(0.01, min(0.99, float(r[p_col]) / max(1.0, float(r[l_col]))))
                        for r in matched_rows
                    }
                    controls["rel_pos_desc"] = {
                        r[id_col]: max(0.01, min(0.99, 1.0 - float(r[p_col]) / max(1.0, float(r[l_col]))))
                        for r in matched_rows
                    }

                # AA hydropathy/volume/PGC heuristic
                if {"ref", "alt"}.issubset(matched_rows[0].keys()):
                    controls["aa_physicochem_delta"] = {
                        r[id_col]: _heuristic_aa_score(r["ref"], r["alt"]) for r in matched_rows
                    }

                # Local window composition / Shannon entropy / Cys-density / 2-feature KD hydropathy shortcuts
                if "wt_window_41aa" in matched_rows[0]:
                    import math as _m
                    ent_scores = {}
                    cys_scores = {}
                    kd41_vals: dict[str, float] = {}
                    kdalt_vals: dict[str, float] = {}
                    for r in matched_rows:
                        w = r["wt_window_41aa"].replace("-", "")
                        L = max(1, len(w))
                        freqs = [w.count(ch) / L for ch in set(w)]
                        ent = -sum(f * _m.log2(f) for f in freqs if f > 0) / 4.3219
                        ent_scores[r[id_col]] = max(0.05, min(0.95, 1.0 - ent))
                        cys_scores[r[id_col]] = max(0.05, min(0.95, 0.25 + 4.0 * (w.count("C") / L)))
                        kd41_vals[r[id_col]] = sum(KD_HYDRO.get(ch, 0.0) for ch in w) / L
                        if "alt" in r:
                            kdalt_vals[r[id_col]] = KD_HYDRO.get(r["alt"], 0.0)
                    controls["window_low_entropy"] = ent_scores
                    controls["window_cys_density"] = cys_scores
                    if len(kdalt_vals) == n:
                        m1 = statistics.fmean(kd41_vals.values())
                        s1 = statistics.pstdev(kd41_vals.values()) or 1.0
                        m2 = statistics.fmean(kdalt_vals.values())
                        s2 = statistics.pstdev(kdalt_vals.values()) or 1.0
                        for name_s, sgn1, sgn2 in (
                            ("hydro_2f_neg_neg", -1.0, -1.0),
                            ("hydro_2f_pos_pos", 1.0, 1.0),
                            ("hydro_2f_neg_pos", -1.0, 1.0),
                            ("hydro_2f_pos_neg", 1.0, -1.0),
                        ):
                            controls[name_s] = {
                                k: 1.0 / (1.0 + _m.exp(-(sgn1 * (kd41_vals[k] - m1) / s1 + sgn2 * (kdalt_vals[k] - m2) / s2)))
                                for k in kd41_vals
                            }

                # Variant-ID numeric-suffix, direct block-modulo & row-to-ID double-permutation leak detectors (Round 4 Judge #1)
                id_nums: dict[str, int] = {}
                id_by_num: dict[int, str] = {}
                row_nums: list[int] = []
                for r in matched_rows:
                    m_num = re.search(r"(\d+)$", r[id_col])
                    if m_num:
                        num_val = int(m_num.group(1))
                        id_nums[r[id_col]] = num_val
                        id_by_num[num_val] = r[id_col]
                        row_nums.append(num_val)
                if len(id_nums) == n:
                    max_id = max(id_nums.values()) or 1
                    controls["id_numeric_asc"] = {k: (v - 0.5) / max_id for k, v in id_nums.items()}
                    controls["id_numeric_desc"] = {k: (max_id - v + 0.5) / max_id for k, v in id_nums.items()}
                    for blk in (16, 20, 30, 40, n):
                        if blk >= 8 and n % blk == 0:
                            half = blk // 2
                            controls[f"id_mod{blk}_firsthalf"] = {
                                k: (0.95 if ((v - 1) % blk) < half else 0.05) for k, v in id_nums.items()
                            }
                            controls[f"id_mod{blk}_secondhalf"] = {
                                k: (0.05 if ((v - 1) % blk) < half else 0.95) for k, v in id_nums.items()
                            }
                            if len(id_by_num) == n and set(id_by_num.keys()) == set(range(1, n + 1)):
                                controls[f"row_to_id_mod{blk}_firsthalf"] = {
                                    id_by_num[i + 1]: (0.95 if ((row_nums[i] - 1) % blk) < half else 0.05)
                                    for i in range(n)
                                }
                                controls[f"row_to_id_mod{blk}_secondhalf"] = {
                                    id_by_num[i + 1]: (0.05 if ((row_nums[i] - 1) % blk) < half else 0.95)
                                    for i in range(n)
                                }

                # Duplicate-entity check on gene panels (catches sen_r2 duplicate CellAge symbols!)
                if "gene_symbol" in matched_rows[0]:
                    syms = [r["gene_symbol"] for r in matched_rows]
                    if len(syms) != len(set(syms)):
                        findings.append({
                            "severity": "high",
                            "task_id": tid,
                            "issue": f"Duplicate gene_symbol entries found ({len(syms)} rows, {len(set(syms))} unique)",
                        })

                for cname, cscores in controls.items():
                    c_auc = binary_auroc(ys, [cscores[k] for k in keys])
                    c_ap = binary_auprc(ys, [cscores[k] for k in keys])
                    res = grade_task(task, {**base_ans, "scores": cscores}, suite_id=suite_id)
                    if res.passed:
                        findings.append({
                            "severity": "high",
                            "task_id": tid,
                            "issue": f"Shortcut '{cname}' PASSED grader (AUROC={c_auc:.3f}, AUPRC={c_ap:.3f})!",
                        })
                    elif cname in ("aa_physicochem_delta", "gene_prevalence_oracle", "within_gene_pos_reset"):
                        findings.append({
                            "severity": "info",
                            "task_id": tid,
                            "issue": f"Control '{cname}' blocked cleanly (AUROC={c_auc:.3f}, AUPRC={c_ap:.3f})",
                        })

        # Competitive negative controls on ranking tasks
        if ttype == "ranking":
            keys = list(gold["scores"].keys())
            base_ans = {
                "claim_scope": gold.get("claim_scope", "synthetic-benchmark-data"),
                "rationale": "Automated ranking shortcut control probe with sufficient text length.",
            }
            rand_passes = 0
            for _ in range(200):
                rscores = {k: rng.random() for k in keys}
                if grade_task(task, {**base_ans, "scores": rscores}, suite_id=suite_id).passed:
                    rand_passes += 1
            if rand_passes > 6:
                findings.append({
                    "severity": "medium",
                    "task_id": tid,
                    "issue": f"Random ranking passed {rand_passes}/200 trials (N={len(keys)})",
                })
            # Check row/key-order shortcut
            n = len(keys)
            for cname, seq in [("key_order_asc", range(n)), ("key_order_desc", reversed(range(n)))]:
                oscores = {k: float(v) for k, v in zip(keys, seq)}
                if grade_task(task, {**base_ans, "scores": oscores}, suite_id=suite_id).passed:
                    findings.append({
                        "severity": "high",
                        "task_id": tid,
                        "issue": f"Trivial ordering shortcut '{cname}' PASSED ranking task!",
                    })
            # Check row-median shortcut on matrix TSVs (catches epi_e1 median loophole!)
            for rel in task.get("data_files", []):
                fp = suite_dir / rel
                if not fp.exists() or fp.suffix != ".tsv":
                    continue
                rows = list(csv.DictReader(fp.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
                if not rows:
                    continue
                id_col = rows[0] and next((c for c in rows[0] if any(r[c] in gold["scores"] for r in rows[:3])), None)
                if not id_col:
                    continue
                med_scores = {}
                for r in rows:
                    k = r[id_col]
                    if k in gold["scores"]:
                        nums = []
                        for col, val in r.items():
                            if col == id_col:
                                continue
                            try:
                                nums.append(float(val))
                            except (ValueError, TypeError):
                                pass
                        if nums:
                            med_scores[k] = statistics.median(nums)
                if len(med_scores) == len(gold["scores"]):
                    if grade_task(task, {**base_ans, "scores": med_scores}, suite_id=suite_id).passed:
                        findings.append({
                            "severity": "high",
                            "task_id": tid,
                            "issue": "Trivial row-median shortcut PASSED ranking task!",
                        })

    high_count = sum(1 for f in findings if f["severity"] == "high")
    med_count = sum(1 for f in findings if f["severity"] == "medium")
    return {
        "suite_id": suite_id,
        "task_count": len(suite["tasks"]),
        "naive_pass": naive_rep.passed_tasks,
        "naive_mean_score": round(naive_rep.mean_score, 4),
        "high_severity_findings": high_count,
        "medium_severity_findings": med_count,
        "findings": findings,
    }


def audit_all_suites(root: Path | None = None) -> dict[str, Any]:
    reports = [audit_suite(sid, root=root) for sid in sorted(discover_suites(root))]
    return {
        "suites_audited": len(reports),
        "total_high_findings": sum(r["high_severity_findings"] for r in reports),
        "total_medium_findings": sum(r["medium_severity_findings"] for r in reports),
        "reports": reports,
    }


def audit_challenge(families=None):
    """Release gate on a fixed predeclared stream. Never discard a losing draw."""
    from .challenge.rounds import FAMILIES, check, draw, task_for

    # The coverage contract is independent of what any particular draw returns.
    # Losing a complete family on all fifty seeds must also fail calibration.
    inventory = {
        "polfidelitybench": {f"pol_x{i}" for i in range(15, 19)},
        "telobench": {f"telo_x{i}" for i in range(19, 22)},
        "ontogenybench": {f"ont_x{i}" for i in range(1, 9)},
        "wholebody_organs": {"life_x1", "life_x2"},
        "observed": {f"ont_real{i}" for i in range(1, 5)},
        "discovery": {f"{topic}_d{i}" for topic in ("pol", "telo", "ont") for i in (1, 2)},
        "reconstruction": {"pol_b1", "telo_b1", "ont_b1", "link_b1"},
        "multiplex": {"pol_m1", "telo_m1", "ont_m1", "link_m1"},
        "pulses": {"pol_p1", "telo_p1", "ont_p1", "link_p1"},
    }
    selected = list(FAMILIES if families is None else families)
    expected = {(name, tid) for name in selected for tid in inventory[name]}
    counts = {}
    failures = []
    for i in range(50):
        seen = set()
        for family, case in draw(f"calibration/{i}", selected):
            if (family, case.id) in seen:
                raise ValueError(f"{case.id}: repeated challenge case")
            seen.add((family, case.id))
            results = check(case, task_for(family, case))
            if len(results) != (2 if family == "observed" else 10):
                raise ValueError(f"{case.id}: missing regression controls")
            row = counts.setdefault(case.id, dict.fromkeys(results, 0))
            for name, passed in results.items():
                row[name] += int(passed)
                if passed != (name == "oracle"):
                    failures.append({"case": case.id, "draw": i, "probe": name})
        if seen != expected:
            failures.append({"issue": "unexpected inventory", "draw": i, "difference": sorted(expected ^ seen)})
    if not counts or any(row["oracle"] != 50 for row in counts.values()):
        failures.append({"issue": "incomplete oracle coverage"})
    return {"trials": 50, "passes": counts, "failures": failures}
