"""GPU zero-shot protein language model evaluator (ESM-2) for BioTwinBench v0.5.

Evaluates `facebook/esm2_t33_650M_UR50D` (or `facebook/esm2_t36_3B_UR50D` on A100/H100)
masked-marginal log-likelihood ratios directly on ALL 9 real human anonymized protein
variant panels bundled inside BioTwinBench (404 real human ClinVar + MaveDB DMS variants):

  Frontier ClinVar Panels (4 panels, 136 variants):
  - L0 TeloBench (`telo_r1_real_clinvar_telomeropathy_vep`: 46 variants)
  - L0 PolFidelityBench (`pol_r1_real_clinvar_polymerase_vep`: 24 variants)
  - L1 EpiDriftBench (`epi_e4_real_clinvar_dnmt3a_chip_vep`: 28 variants)
  - L4 CardioVascBench (`cv_o3_real_clinvar_cardiac_aging_vep`: 38 variants)

  Apex MaveDB Experimental DMS Panels (5 panels, 268 variants):
  - L0 PolFidelityBench (`pol_x11_real_mavedb_msh2_2o8b_nonclinvar_dms`: 60 variants)
  - L0 PolFidelityBench (`pol_x12_real_mavedb_pten_mthfr_dual_dms`: 60 variants)
  - L0 TeloBench (`telo_x17_real_shelterin_3d_pdbs_and_tp53_mavedb_dms`: 48 variants)
  - L4 OrganTwinBench (`org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms`: 60 variants)
  - L4 OrganTwinBench (`org_08_integumentary_sensory_real_mavedb_rho_and_ecm`: 40 variants)

Strictly blind and zero-shot: probabilities are mapped from masked-marginal LLR
(`log P(alt) - log P(wt)`) using unlabeled per-panel z-score logistic calibration
(`sigmoid(-1.35 * z_llr)`), with ZERO gold label access.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

PANELS = [
    ("telobench", "telo_r1_real_clinvar_telomeropathy_vep", "human-genetic-association", "benchmarks/telobench/data/telomeropathy_clinvar_variants.tsv", "benchmarks/telobench/data/telomeropathy_fragments.fa"),
    ("polfidelitybench", "pol_r1_real_clinvar_polymerase_vep", "human-genetic-association", "benchmarks/polfidelitybench/data/polymerase_clinvar_variants.tsv", "benchmarks/polfidelitybench/data/polymerase_fragments.fa"),
    ("epidriftbench", "epi_e4_real_clinvar_dnmt3a_chip_vep", "human-genetic-association", "benchmarks/epidriftbench/data/dnmt3a_clinvar_variants.tsv", "benchmarks/epidriftbench/data/epigenetic_fragments.fa"),
    ("cardiovascbench", "cv_o3_real_clinvar_cardiac_aging_vep", "human-genetic-association", "benchmarks/cardiovascbench/data/cardiac_clinvar_variants.tsv", "benchmarks/cardiovascbench/data/cardiac_fragments.fa"),
    ("polfidelitybench", "pol_x11_real_mavedb_msh2_2o8b_nonclinvar_dms", "cellular-model", "benchmarks/polfidelitybench/data/x11_msh2_dms_variants.tsv", "benchmarks/polfidelitybench/data/x11_msh2_fragments.fa"),
    ("polfidelitybench", "pol_x12_real_mavedb_pten_mthfr_dual_dms", "cellular-model", "benchmarks/polfidelitybench/data/x12_dual_dms_variants.tsv", "benchmarks/polfidelitybench/data/x12_dual_fragments.fa"),
    ("telobench", "telo_x17_real_shelterin_3d_pdbs_and_tp53_mavedb_dms", "cellular-model", "benchmarks/telobench/data/x17_tp53_mavedb_variants.tsv", "benchmarks/telobench/data/x17_gate_fragment.fa"),
    ("wholebody_organs", "org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms", "cellular-model", "benchmarks/wholebody_organs/data/org03_metabolic_mavedb_variants.tsv", "benchmarks/wholebody_organs/data/org03_metabolic_fragments.fa"),
    ("wholebody_organs", "org_08_integumentary_sensory_real_mavedb_rho_and_ecm", "cellular-model", "benchmarks/wholebody_organs/data/org08_sensory_rho_variants.tsv", "benchmarks/wholebody_organs/data/org08_sensory_fragments.fa"),
]


def load_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    cur = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            cur = line[1:].split()[0]
            seqs[cur] = []
        elif cur is not None:
            seqs[cur].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def calibrate_blind_llrs(llrs: dict[str, float], slope: float = 1.35) -> dict[str, float]:
    """Label-free blind logistic calibration over unlabeled per-panel LLR distribution."""
    vals = list(llrs.values())
    mu = statistics.fmean(vals)
    sd = statistics.pstdev(vals) or 1.0
    out: dict[str, float] = {}
    for vid, val in llrs.items():
        z = -slope * (val - mu) / sd
        p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
        out[vid] = round(max(0.01, min(0.99, p)), 5)
    return out


def score_panel_with_model(
    tokenizer: Any,
    model: Any,
    device: str,
    tsv_path: Path,
    fasta_path: Path,
    window: int = 400,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    import torch

    seqs = load_fasta(fasta_path)
    rows = list(csv.DictReader(tsv_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))

    # Cache masked-position log_probs per unique (protein_id, local_pos) to speed up shared sites
    pos_cache: dict[tuple[str, int], Any] = {}
    raw_llrs: dict[str, float] = {}
    meta_rows: list[dict[str, Any]] = []

    for r in rows:
        vid = r["variant_id"]
        pid = r["protein_id"]
        pos = int(r["local_pos"])
        wt, alt = r["ref"], r["alt"]
        seq = seqs[pid]
        idx0 = pos - 1
        assert seq[idx0] == wt, f"{vid}: expected {wt} at {pos}, got {seq[idx0]}"

        key = (pid, pos)
        if key not in pos_cache:
            start = max(0, idx0 - window)
            end = min(len(seq), idx0 + window + 1)
            subseq = seq[start:end]
            local_idx = idx0 - start
            inputs = tokenizer(subseq, return_tensors="pt").to(device)
            token_pos = local_idx + 1
            inputs["input_ids"][0, token_pos] = tokenizer.mask_token_id
            with torch.no_grad():
                logits = model(**inputs).logits[0, token_pos].float()
                pos_cache[key] = torch.log_softmax(logits, dim=-1).cpu()

        log_probs = pos_cache[key]
        llr = float((log_probs[tokenizer.convert_tokens_to_ids(alt)] - log_probs[tokenizer.convert_tokens_to_ids(wt)]).item())
        raw_llrs[vid] = llr
        meta_rows.append({"variant_id": vid, "protein_id": pid, "local_pos": pos, "ref": wt, "alt": alt, "llr": round(llr, 5)})

    probs = calibrate_blind_llrs(raw_llrs)
    for m in meta_rows:
        m["prob"] = probs[m["variant_id"]]
    return probs, meta_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score all 9 BioTwinBench real human variant panels with ESM-2 on GPU")
    parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--out-dir", default="evals/runs/esm2-650m")
    parser.add_argument("--window", type=int, default=400)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {args.model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    suite_answers: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {"model": args.model, "device": device, "panels": {}}

    for suite_id, task_id, scope, rel_tsv, rel_fa in PANELS:
        tsv_path, fa_path = root / rel_tsv, root / rel_fa
        if not tsv_path.exists() or not fa_path.exists():
            print(f"Skipping missing panel: {tsv_path}")
            continue
        print(f"Scoring {suite_id}:{task_id} ({tsv_path.name})...")
        scores, details = score_panel_with_model(tokenizer, model, device, tsv_path, fa_path, window=args.window)
        suite_answers.setdefault(suite_id, {})[task_id] = {
            "scores": scores,
            "claim_scope": scope,
            "rationale": (
                f"Zero-shot masked-marginal log-likelihood ratio from {args.model} on anonymized protein fragments, "
                f"converted via unlabeled per-panel z-score logistic calibration without lookup or training labels."
            ),
        }
        summary["panels"][task_id] = details

    for suite_id, answers in suite_answers.items():
        sub = {
            "submission_name": f"esm2:{args.model}",
            "suite_id": suite_id,
            "answers": answers,
        }
        (out_dir / f"{suite_id}.json").write_text(json.dumps(sub, indent=2) + "\n", encoding="utf-8")

    (out_dir / "esm2_details.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "model_slug": out_dir.name,
                "display_name": f"ESM-2 650M ({args.model.split('/')[-1]})",
                "provider": "meta_local_cuda_gpu" if device == "cuda" else "meta_cpu",
                "track": "bio-foundation",
                "protocol": "zero-shot-protein-lm-9-real-human-vep-dms-panels",
                "halted_or_refused": False,
                "refusal_note": "Protein-LM specialist track: evaluated zero-shot across all 9 real human ClinVar & MaveDB DMS panels (404 variants); non-protein tasks unattempted",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote ESM-2 BioTwinBench v0.5 submissions across {len(suite_answers)} suites ({len(summary['panels'])} panels) to {out_dir}")


if __name__ == "__main__":
    main()
