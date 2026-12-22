"""Universal multiformat & native bioinformatics exporters for BioTwinBench.

Makes BioTwinBench natively consumable across Python, R/Bioconductor, Julia, Rust,
TypeScript, PyMOL/ChimeraX, COPASI, Hugging Face Datasets, and lm-evaluation-harness:

1. **Hugging Face Datasets (`export_huggingface_dataset`):**
   - Writes `data/test.jsonl` (gold-stripped blind prompts + embedded metadata),
     `data/reference.jsonl` (full tasks with gold), `dataset_info.json`, `README.md`
     YAML Dataset Card, and `lm_eval_biotwinbench.yaml`.
2. **Native Bioinformatics Formats (`export_bio_formats`):**
   - **VCF v4.2 (`.vcf`):** Real human variant panels exported in standard Variant Call Format.
   - **RCSB PDB (`.pdb`):** Rotated 3D cryo-EM/X-ray structures (`7BG9`, `7TRD`, `5H65`,
     `1W0T`, `1XJV`, `6TNY`, `9B8T`, `4ZTZ`, `2O8B`) exported as valid PDB `ATOM`/`HETATM` files.
   - **FASTQ (`.fastq`):** Raw Nanopore telomere long reads (`telo_r2`) exported in Phred+33 FASTQ.
   - **SBML Level 3 Version 2 (`.sbml`):** Core mechanistic aging ODE systems exported as
     valid Systems Biology Markup Language XML for COPASI, Tellurium, Julia `SBML.jl`, and R.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from ..loader import discover_suites, load_registry, load_suite


def export_huggingface_dataset(output_dir: Path, suite_ids: list[str] | None = None, root: Path | None = None) -> dict[str, Any]:
    """Export BioTwinBench into Hugging Face Datasets JSONL + Dataset Card + lm-eval YAML."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_suites(root)
    selected = suite_ids or sorted(discovered.keys())

    blind_rows: list[dict[str, Any]] = []
    ref_rows: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}

    for sid in selected:
        suite, suite_dir = load_suite(sid, root=root)
        if sid == "vision_bio":
            shutil.copyfile(suite_dir / "data/PROVENANCE_HPA.json", output_dir / "PROVENANCE_HPA.json")
        for task in suite["tasks"]:
            tier = str(task.get("tier", "control"))
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            attachments: list[dict[str, Any]] = []
            for rel in task.get("data_files", []):
                fp = suite_dir / rel
                target = output_dir / "benchmarks" / sid / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fp, target)
                is_binary = fp.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
                attachments.append(
                    {
                        "path": f"benchmarks/{sid}/{rel}",
                        "format": fp.suffix.lstrip(".").lower() or "txt",
                        "binary": is_binary,
                        "bytes": fp.stat().st_size if fp.exists() else 0,
                    }
                )
            base_row = {
                "id": task["id"],
                "suite_id": sid,
                "layer": suite["layer"],
                "tier": tier,
                "task_type": task["task_type"],
                "prompt": task["prompt"],
                "output_schema_hint": task.get("output_schema_hint", ""),
                "data_files": attachments,
                "sources": task.get("sources", []),
            }
            blind_rows.append(base_row)
            ref_rows.append({**base_row, "gold": task["gold"]})

    (data_dir / "blind_test.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in blind_rows), encoding="utf-8"
    )
    (data_dir / "reference_with_gold.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ref_rows), encoding="utf-8"
    )

    info = {
        "dataset_name": "biotwinbench",
        "license": "other",
        "suite_count": len(selected),
        "total_tasks": len(blind_rows),
        "tier_counts": tier_counts,
        "suites": selected,
    }
    (output_dir / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    readme = f"""---
license: other
task_categories:
  - question-answering
  - tabular-classification
  - image-to-text
tags:
  - biology
  - computational-biology
  - aging
  - longevity
  - digital-twin
  - benchmark
pretty_name: BioTwinBench
configs:
  - config_name: blind_test
    data_files:
      - split: test
        path: data/blind_test.jsonl
---

# BioTwinBench (Hugging Face Multiformat Export)

- **Suites:** {len(selected)} ({", ".join(selected)})
- **Total Deterministic Tasks:** {len(blind_rows)}
- **Tier Breakdown:** {json.dumps(tier_counts)}
- **Canonical Reference Grader:** `pip install git+https://github.com/Flygon-LC/biotwinbench.git`
- **Live Leaderboard:** https://labs.flygonlc.com/aging/bench#biotwinbench

Code is Apache-2.0. Data retain upstream terms. Human Protein Atlas images in vis_07 and vis_08
are adapted under CC BY-SA 3.0. See PROVENANCE_HPA.json for attribution when vision is included.

> Use `data/blind_test.jsonl` for blind model evaluation. `data/reference_with_gold.jsonl` is provided for local verification and offline scoring.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    lm_eval_yaml = f"""# EleutherAI lm-evaluation-harness task stub for BioTwinBench
task: biotwinbench_blind
dataset_path: json
dataset_kwargs:
  data_files:
    test: data/blind_test.jsonl
test_split: test
output_type: generate_until
doc_to_text: "{{{{prompt}}}}\\n\\n{{{{output_schema_hint}}}}\\nOutput strictly valid JSON."
doc_to_target: "{{{{id}}}}"
generation_kwargs:
  temperature: 0.0
  max_gen_toks: 2048
metadata:
  version: 0.5
  grader: "biotwinbench grade <suite_id> <submission.json>"
"""
    (output_dir / "lm_eval_biotwinbench.yaml").write_text(lm_eval_yaml, encoding="utf-8")
    return info


def _aa1_to_aa3(code: str) -> str:
    table = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }
    return table.get(code.strip().upper(), code.strip().upper()[:3] or "UNK")


def _export_tsv_as_vcf(tsv_path: Path, out_vcf: Path, suite_id: str, task_id: str) -> int:
    rows = list(csv.DictReader(tsv_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    if not rows or not {"variant_id", "ref", "alt"}.issubset(rows[0].keys()):
        return 0
    lines = [
        "##fileformat=VCFv4.2",
        f"##source=BioTwinBench:{suite_id}:{task_id}",
        '##INFO=<ID=PROT,Number=1,Type=String,Description="Anonymized protein/fragment identifier">',
        '##INFO=<ID=FRAGLEN,Number=1,Type=Integer,Description="Fragment length in amino acids">',
        '##INFO=<ID=AA_REF,Number=1,Type=String,Description="Reference amino acid (1-letter)">',
        '##INFO=<ID=AA_ALT,Number=1,Type=String,Description="Alternate amino acid (1-letter)">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]
    count = 0
    for r in rows:
        chrom = r.get("protein_id", "PROT_1")
        pos = r.get("local_pos") or r.get("pos") or "1"
        vid = r["variant_id"]
        ref_aa = r["ref"].strip().upper()
        alt_aa = r["alt"].strip().upper()
        flen = r.get("fragment_len") or r.get("protein_len") or "0"
        info = f"PROT={chrom};FRAGLEN={flen};AA_REF={ref_aa};AA_ALT={alt_aa}"
        lines.append(f"{chrom}\t{pos}\t{vid}\t{_aa1_to_aa3(ref_aa)}\t{_aa1_to_aa3(alt_aa)}\t.\tPASS\t{info}")
        count += 1
    out_vcf.parent.mkdir(parents=True, exist_ok=True)
    out_vcf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count


def _export_3d_tsv_as_pdb(tsv_path: Path, out_dir: Path, prefix: str) -> list[str]:
    rows = list(csv.DictReader(tsv_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    if not rows:
        return []
    cols = set(rows[0].keys())
    if not {"x", "y", "z"}.issubset(cols):
        return []
    group_col = next((c for c in ("structure_id", "complex_id", "complex", "model_id") if c in cols), None)
    groups: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        g = r[group_col] if group_col else prefix
        groups.setdefault(g, []).append(r)

    written: list[str] = []
    chain_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    for gname, grows in groups.items():
        chain_map: dict[str, str] = {}
        pdb_lines = [f"HEADER    BIOTWINBENCH ROTATED 3D STRUCTURE       {gname[:18].upper()}"]
        serial = 1
        for r in grows:
            raw_chain = r.get("chain_id") or r.get("chain") or "A"
            if raw_chain not in chain_map:
                chain_map[raw_chain] = raw_chain if len(raw_chain) == 1 else chain_chars[len(chain_map) % len(chain_chars)]
            ch = chain_map[raw_chain]
            atom = (r.get("atom_name") or r.get("atom") or "CA").strip()[:4]
            resname = (r.get("res_name") or r.get("resname") or r.get("res") or r.get("residue") or "ALA").strip()[:3].upper()
            resseq_raw = r.get("res_seq") or r.get("res_idx") or r.get("resseq") or r.get("resid") or r.get("local_pos") or "1"
            try:
                resseq = int(float(resseq_raw))
            except ValueError:
                resseq = serial
            x, y, z = float(r["x"]), float(r["y"]), float(r["z"])
            rec = "HETATM" if resname in {"MG", "MN", "ZN", "SF4", "ADP", "ATP", "TTP", "DCP", "DOC", "GTP"} else "ATOM  "
            elem = (r.get("element") or atom[0]).strip()[:2].upper()
            pdb_lines.append(
                f"{rec}{serial:5d} {atom:>4s} {resname:>3s} {ch:1s}{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
            )
            serial += 1
        pdb_lines.append("END")
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in f"{prefix}_{gname}")
        out_p = out_dir / f"{safe}.pdb"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")
        written.append(out_p.name)
    return written


def _export_nanopore_fastq(suite_dir: Path, out_fastq: Path) -> int:
    fa_src = suite_dir / "data/raw_nanopore_telomere_reads.fa"
    if not fa_src.exists():
        return 0
    lines: list[str] = []
    cur_hdr: str | None = None
    cur_seq: list[str] = []

    def _flush() -> None:
        if cur_hdr and cur_seq:
            seq = "".join(cur_seq).strip()
            if seq:
                lines.extend([f"@{cur_hdr}", seq, "+", "5" * len(seq)])

    for raw in fa_src.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith(">"):
            _flush()
            cur_hdr = s[1:].strip()
            cur_seq = []
        else:
            cur_seq.append(s)
    _flush()
    if not lines:
        return 0
    out_fastq.parent.mkdir(parents=True, exist_ok=True)
    out_fastq.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines) // 4


def _build_sbml_document(
    model_id: str,
    model_name: str,
    species: list[tuple[str, float]],
    params: list[tuple[str, float]],
    rules: list[tuple[str, str, str]],
) -> str:
    sp_xml = "\n".join(
        f'        <species id="{xml_escape(sid)}" compartment="body" initialAmount="{val:.6g}" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>'
        for sid, val in species
    )
    pr_xml = "\n".join(
        f'        <parameter id="{xml_escape(pid)}" value="{val:.6g}" constant="true"/>'
        for pid, val in params
    )
    rl_xml = "\n".join(
        f'        <rateRule variable="{xml_escape(var)}">\n'
        f'          <notes><body xmlns="http://www.w3.org/1999/xhtml">{xml_escape(expr_note)}</body></notes>\n'
        f'          <math xmlns="http://www.w3.org/1998/Math/MathML">\n'
        f'            {mathml}\n'
        f'          </math>\n'
        f'        </rateRule>'
        for var, expr_note, mathml in rules
    )
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="{xml_escape(model_id)}" name="{xml_escape(model_name)}">
    <listOfCompartments>
      <compartment id="body" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
{sp_xml}
    </listOfSpecies>
    <listOfParameters>
{pr_xml}
    </listOfParameters>
    <listOfRules>
{rl_xml}
    </listOfRules>
  </model>
</sbml>
'''


def export_bio_formats(output_dir: Path, root: Path | None = None) -> dict[str, Any]:
    """Export BioTwinBench biological assets into native .vcf, .pdb, .fastq, and .sbml files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    vcf_dir = output_dir / "vcf"
    pdb_dir = output_dir / "pdb"
    fq_dir = output_dir / "fastq"
    sbml_dir = output_dir / "sbml"
    sbml_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"vcf": [], "pdb": [], "fastq": [], "sbml": []}

    for sid in sorted(discover_suites(root)):
        suite, suite_dir = load_suite(sid, root=root)
        for task in suite["tasks"]:
            tid = task["id"]
            for rel in task.get("data_files", []):
                fp = suite_dir / rel
                if not fp.exists() or fp.suffix.lower() != ".tsv":
                    continue
                if task["task_type"] == "variant_scoring":
                    n = _export_tsv_as_vcf(fp, vcf_dir / f"{sid}_{tid}.vcf", sid, tid)
                    if n:
                        summary["vcf"].append({"file": f"vcf/{sid}_{tid}.vcf", "variants": n})
                if "3d" in fp.name.lower() or "holoenzyme" in fp.name.lower() or "2o8b" in fp.name.lower() or "4ztz" in fp.name.lower():
                    pdbs = _export_3d_tsv_as_pdb(fp, pdb_dir, f"{sid}_{fp.stem}")
                    for p in pdbs:
                        summary["pdb"].append(f"pdb/{p}")

        if sid == "telobench":
            n_reads = _export_nanopore_fastq(suite_dir, fq_dir / "telo_r2_nanopore_reads.fastq")
            if n_reads:
                summary["fastq"].append({"file": "fastq/telo_r2_nanopore_reads.fastq", "reads": n_reads})

    # Export canonical executable SBML Level 3 v2 XML models (with full W3C MathML <math> ASTs)
    sbml_models = [
        (
            "karin_senescence_sr.sbml",
            "karin_senescence_sr",
            "Karin Saturating-Removal Cellular Senescence ODE (SenescenceBench)",
            [("X_senescent", 0.05)],
            [("eta", 0.0027), ("beta", 0.246), ("kappa", 0.671)],
            [
                (
                    "X_senescent",
                    "dX/dt = eta * time - beta * X / (kappa + X)",
                    "<apply><minus/><apply><times/><ci>eta</ci><csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\">time</csymbol></apply><apply><divide/><apply><times/><ci>beta</ci><ci>X_senescent</ci></apply><apply><plus/><ci>kappa</ci><ci>X_senescent</ci></apply></apply></apply>",
                )
            ],
        ),
        (
            "windkessel_3element.sbml",
            "windkessel_3element",
            "3-Element Arterial Windkessel Hemodynamics (CardioVascBench)",
            [("P_wk", 80.0)],
            [("Q_mean", 83.33), ("R_peripheral", 0.98), ("Z_c", 0.075), ("C_arterial", 1.50)],
            [
                (
                    "P_wk",
                    "dP_wk/dt = (Q_mean - P_wk / R_peripheral) / C_arterial",
                    "<apply><divide/><apply><minus/><ci>Q_mean</ci><apply><divide/><ci>P_wk</ci><ci>R_peripheral</ci></apply></apply><ci>C_arterial</ci></apply>",
                )
            ],
        ),
        (
            "cardiorenal_raas.sbml",
            "cardiorenal_raas",
            "Coupled Cardiorenal-RAAS-Fluid Balance ODE (CouplingBench)",
            [("V_plasma", 3.0), ("RAAS", 1.0)],
            [("k_intake", 1.8), ("k_nat", 0.6), ("k_renin", 0.65), ("k_raas_clear", 0.65), ("V_set", 3.0)],
            [
                (
                    "V_plasma",
                    "dV/dt = k_intake - k_nat * V_plasma / RAAS",
                    "<apply><minus/><ci>k_intake</ci><apply><divide/><apply><times/><ci>k_nat</ci><ci>V_plasma</ci></apply><ci>RAAS</ci></apply></apply>",
                ),
                (
                    "RAAS",
                    "dRAAS/dt = k_renin * (V_set / V_plasma) - k_raas_clear * RAAS",
                    "<apply><minus/><apply><times/><ci>k_renin</ci><apply><divide/><ci>V_set</ci><ci>V_plasma</ci></apply></apply><apply><times/><ci>k_raas_clear</ci><ci>RAAS</ci></apply></apply>",
                ),
            ],
        ),
        (
            "human_body_10organ.sbml",
            "human_body_10organ",
            "BioTwinBench 10-Organ Closed-Loop Human Aging Core Module (HumanBodyEngine)",
            [
                ("telo_attrition", 0.05), ("senescent_load", 0.03),
                ("nephron_reserve", 1.0), ("aec2_telo_reserve", 0.96), ("lsec_integrity", 0.97),
            ],
            [("k_telo", 0.0085), ("k_sen_prod", 0.018), ("k_sen_clear", 0.14), ("K_s", 0.25), ("k_neph", 0.006), ("k_aec2", 0.007), ("k_lsec", 0.005)],
            [
                (
                    "telo_attrition",
                    "d(telo_attrition)/dt = k_telo * (1 - telo_attrition)",
                    "<apply><times/><ci>k_telo</ci><apply><minus/><cn>1</cn><ci>telo_attrition</ci></apply></apply>",
                ),
                (
                    "senescent_load",
                    "dS/dt = k_sen_prod * (0.3 + telo_attrition) - k_sen_clear * S / (K_s + S)",
                    "<apply><minus/><apply><times/><ci>k_sen_prod</ci><apply><plus/><cn>0.3</cn><ci>telo_attrition</ci></apply></apply><apply><divide/><apply><times/><ci>k_sen_clear</ci><ci>senescent_load</ci></apply><apply><plus/><ci>K_s</ci><ci>senescent_load</ci></apply></apply></apply>",
                ),
                (
                    "nephron_reserve",
                    "d(nephron)/dt = -k_neph * nephron * (1 + senescent_load)",
                    "<apply><minus/><apply><times/><ci>k_neph</ci><ci>nephron_reserve</ci><apply><plus/><cn>1</cn><ci>senescent_load</ci></apply></apply></apply>",
                ),
                (
                    "aec2_telo_reserve",
                    "d(aec2)/dt = -k_aec2 * aec2 * (1 + telo_attrition)",
                    "<apply><minus/><apply><times/><ci>k_aec2</ci><ci>aec2_telo_reserve</ci><apply><plus/><cn>1</cn><ci>telo_attrition</ci></apply></apply></apply>",
                ),
                (
                    "lsec_integrity",
                    "d(lsec)/dt = -k_lsec * lsec * (1 + senescent_load)",
                    "<apply><minus/><apply><times/><ci>k_lsec</ci><ci>lsec_integrity</ci><apply><plus/><cn>1</cn><ci>senescent_load</ci></apply></apply></apply>",
                ),
            ],
        ),
    ]
    for fn, mid, mname, sp, pr, rl in sbml_models:
        (sbml_dir / fn).write_text(_build_sbml_document(mid, mname, sp, pr, rl), encoding="utf-8")
        summary["sbml"].append(f"sbml/{fn}")

    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
