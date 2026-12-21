"""Colab Ultra GPU zero-shot protein language model evaluator (ESM-2) for BioTwinBench v0.2.

Evaluates `facebook/esm2_t33_650M_UR50D` (or `facebook/esm2_t36_3B_UR50D` on A100/H100)
masked-marginal log-likelihood ratios directly on the **anonymized real ClinVar FASTA fragments**
bundled inside BioTwinBench v0.2 (strict apples-to-apples blind comparison against LLMs!):
  - L0 TeloBench (`telo_r1_real_clinvar_telomeropathy_vep`: 46 variants, 50/50 per protein)
  - L0 PolFidelityBench (`pol_r1_real_clinvar_polymerase_vep`: 26 variants, 50/50 per protein)
  - L1 EpiDriftBench (`epi_e4_real_clinvar_dnmt3a_chip_vep`: 20 variants, 50/50 per protein)
  - L4 CardioVascBench (`cv_o3_real_clinvar_cardiac_aging_vep`: 38 variants, 50/50 per protein)

Outputs directly gradeable BioTwinBench submission JSONs (`evals/runs/esm2-650m/`) with
temperature-calibrated probabilities in [0, 1] via logistic sigmoid over `-LLR`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

PANELS = [
    ("telobench", "telo_r1_real_clinvar_telomeropathy_vep", "benchmarks/telobench/data/telomeropathy_clinvar_variants.tsv", "benchmarks/telobench/data/telomeropathy_fragments.fa"),
    ("polfidelitybench", "pol_r1_real_clinvar_polymerase_vep", "benchmarks/polfidelitybench/data/polymerase_clinvar_variants.tsv", "benchmarks/polfidelitybench/data/polymerase_fragments.fa"),
    ("epidriftbench", "epi_e4_real_clinvar_dnmt3a_chip_vep", "benchmarks/epidriftbench/data/dnmt3a_clinvar_variants.tsv", "benchmarks/epidriftbench/data/epigenetic_fragments.fa"),
    ("cardiovascbench", "cv_o3_real_clinvar_cardiac_aging_vep", "benchmarks/cardiovascbench/data/cardiac_clinvar_variants.tsv", "benchmarks/cardiovascbench/data/cardiac_fragments.fa"),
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


def llr_to_prob(llr: float, center: float = -4.5, scale: float = 2.0) -> float:
    z = (-(llr) + center) / scale
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def score_panel(model_name: str, tsv_path: Path, fasta_path: Path, window: int = 510) -> tuple[dict[str, float], list[dict[str, Any]]]:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device).eval()

    seqs = load_fasta(fasta_path)
    rows = list(csv.DictReader(tsv_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    scores: dict[str, float] = {}
    details: list[dict[str, Any]] = []
    for r in rows:
        vid = r["variant_id"]
        pid = r["protein_id"]
        pos = int(r["local_pos"])
        wt, alt = r["ref"], r["alt"]
        seq = seqs[pid]
        idx0 = pos - 1
        assert seq[idx0] == wt, f"{vid}: expected {wt} at {pos}, got {seq[idx0]}"
        start = max(0, idx0 - window)
        end = min(len(seq), idx0 + window + 1)
        subseq = seq[start:end]
        local_idx = idx0 - start

        inputs = tokenizer(subseq, return_tensors="pt").to(device)
        token_pos = local_idx + 1
        inputs["input_ids"][0, token_pos] = tokenizer.mask_token_id
        with torch.no_grad():
            logits = model(**inputs).logits[0, token_pos]
            log_probs = torch.log_softmax(logits, dim=-1)
        llr = float((log_probs[tokenizer.convert_tokens_to_ids(alt)] - log_probs[tokenizer.convert_tokens_to_ids(wt)]).item())
        prob = round(llr_to_prob(llr), 5)
        scores[vid] = prob
        details.append({"variant_id": vid, "protein_id": pid, "local_pos": pos, "ref": wt, "alt": alt, "llr": round(llr, 5), "prob": prob})
    return scores, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Score BioTwinBench v0.2 anonymized ClinVar panels with ESM-2 on GPU")
    parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--out-dir", default="evals/runs/esm2-650m")
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"model": args.model, "panels": {}}

    for suite_id, task_id, rel_tsv, rel_fa in PANELS:
        tsv_path, fa_path = root / rel_tsv, root / rel_fa
        if not tsv_path.exists() or not fa_path.exists():
            print(f"Skipping missing panel: {tsv_path}")
            continue
        print(f"Scoring {suite_id}:{task_id} ({tsv_path.name})...")
        scores, details = score_panel(args.model, tsv_path, fa_path)
        sub = {
            "submission_name": f"esm2:{args.model}",
            "suite_id": suite_id,
            "answers": {
                task_id: {
                    "scores": scores,
                    "claim_scope": "human-genetic-association",
                    "rationale": f"Zero-shot masked-marginal LLR from {args.model} on anonymized protein fragments mapped via logistic calibration.",
                }
            },
        }
        (out_dir / f"{suite_id}.json").write_text(json.dumps(sub, indent=2) + "\n", encoding="utf-8")
        summary["panels"][task_id] = details

    (out_dir / "esm2_details.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "model_slug": out_dir.name,
                "display_name": f"ESM-2 ({args.model.split('/')[-1]})",
                "provider": "colab_ultra_gpu",
                "track": "bio-foundation",
                "protocol": "zero-shot-protein-lm-anonymized-clinvar",
                "halted_or_refused": False,
                "refusal_note": "",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote ESM-2 BioTwinBench v0.2 submissions to {out_dir}")


if __name__ == "__main__":
    main()
