"""Colab Ultra GPU zero-shot protein language model baseline (ESM-2) for BioTwinBench L0 suites.

Evaluates `facebook/esm2_t33_650M_UR50D` masked-marginal log-likelihood ratios on:
  - TeloBench A1 (`TERT` catalytic triad & hypomorph variants)
  - PolFidelityBench B1 (`POLE`, `POLD1`, `POLG` exonuclease proofreading vs catalytic variants)

Intended to run on Google Colab Ultra (L4 / A100 / H100) via `biotwinbench_colab_quickstart.ipynb`
or programmatically through `googlecolab/colab-mcp`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


# Canonical UniProt accessions for automated sequence retrieval inside Colab
UNIPROT_GENES = {
    "TERT": "O14746",
    "POLE": "Q07864",
    "POLD1": "P28340",
    "POLG": "P54098",
    "POT1": "Q9NUX5",
    "ACD": "Q96AP0",
    "TINF2": "Q9BSI4",
}

BENCHMARK_VARIANTS = {
    "TERT": ["A279T", "A1062T", "H412Y", "V791I", "R865H", "D712A", "D868A", "D869A"],
    "POLE": ["P286R", "V411L", "S459F", "L424V"],
    "POLD1": ["S478N", "D402N"],
    "POLG": ["A467T", "W748S", "G848S", "D257A"],
}


def fetch_uniprot_sequence(accession: str) -> str:
    import urllib.request

    url = f"https://rest.uniprot.org/uniprotkb/{accession}.fasta"
    with urllib.request.urlopen(url, timeout=30) as resp:
        lines = resp.read().decode("utf-8").splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">"))


def score_variants_esm2(model_name: str, seq: str, variants: list[str], window: int = 510) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device).eval()

    results: dict[str, Any] = {}
    for mut in variants:
        wt, pos, alt = mut[0], int(mut[1:-1]), mut[-1]
        idx0 = pos - 1
        if idx0 < 0 or idx0 >= len(seq):
            results[mut] = {"error": f"Position {pos} out of bounds for len={len(seq)}"}
            continue
        actual_wt = seq[idx0]
        start = max(0, idx0 - window)
        end = min(len(seq), idx0 + window + 1)
        subseq = seq[start:end]
        local_idx = idx0 - start

        inputs = tokenizer(subseq, return_tensors="pt").to(device)
        token_pos = local_idx + 1  # account for <cls>
        inputs["input_ids"][0, token_pos] = tokenizer.mask_token_id
        with torch.no_grad():
            logits = model(**inputs).logits[0, token_pos]
            log_probs = torch.log_softmax(logits, dim=-1)
        wt_id = tokenizer.convert_tokens_to_ids(actual_wt)
        alt_id = tokenizer.convert_tokens_to_ids(alt)
        llr = float((log_probs[alt_id] - log_probs[wt_id]).item())
        results[mut] = {
            "uniprot_wt": actual_wt,
            "expected_wt": wt,
            "wt_matches": actual_wt == wt,
            "masked_marginal_llr": round(llr, 5),
            "severity_proxy": round(-llr, 5),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ESM-2 zero-shot baselines for BioTwinBench on GPU")
    parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--genes", nargs="+", default=["TERT", "POLE", "POLD1", "POLG"])
    parser.add_argument("-o", "--output", default="evals/runs/esm2_650m_gpu_scores.json")
    args = parser.parse_args()

    out: dict[str, Any] = {"model": args.model, "genes": {}}
    for gene in args.genes:
        acc = UNIPROT_GENES[gene]
        seq = fetch_uniprot_sequence(acc)
        print(f"Scoring {gene} ({acc}, len={len(seq)}) on {args.model}...")
        out["genes"][gene] = score_variants_esm2(args.model, seq, BENCHMARK_VARIANTS[gene])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved ESM-2 GPU baseline scores to {out_path}")


if __name__ == "__main__":
    main()
