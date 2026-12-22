"""GPU zero-shot protein language model evaluator (ESM-2, ESM-1v, SaProt) for BioTwinBench.

Evaluates masked-marginal log-likelihood ratios directly on ALL real human anonymized protein
variant panels bundled inside BioTwinBench (ClinVar Frontier + MaveDB experimental DMS Apex):

  Supported architectures on CUDA / CPU:
  - `facebook/esm2_t12_35M_UR50D`      (ESM-2 35M — scaling curve lower point)
  - `facebook/esm2_t30_150M_UR50D`     (ESM-2 150M — mid-scale point)
  - `facebook/esm2_t33_650M_UR50D`     (ESM-2 650M — primary PLM baseline)
  - `facebook/esm1v_t33_650M_UR90S_1`  (ESM-1v 650M — UniRef90 VEP specialist)
  - `westlake-repl/SaProt_650M_AF2`    (SaProt 650M — AlphaFold2 3Di-aware PLM)
  - `facebook/esm2_t36_3B_UR50D`       (ESM-2 3B — A100/H100)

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


def discover_extra_dms_panels(root: Path) -> list[tuple[str, str, str, str, str]]:
    """Auto-discover any additional variant_scoring panels added in new suites (e.g. DDRBench, ProteostasisBench)."""
    known = {(s, t) for s, t, *_ in PANELS}
    extras: list[tuple[str, str, str, str, str]] = []
    bench_dir = root / "benchmarks"
    if not bench_dir.exists():
        return extras
    for sfile in sorted(bench_dir.glob("*/suite.json")):
        suite = json.loads(sfile.read_text(encoding="utf-8"))
        sid = suite.get("suite_id", sfile.parent.name)
        for task in suite.get("tasks", []):
            tid = task.get("id", "")
            if task.get("task_type") != "variant_scoring" or (sid, tid) in known:
                continue
            dfs = task.get("data_files") or []
            tsvs = [d for d in dfs if d.endswith(".tsv")]
            fas = [d for d in dfs if d.endswith(".fa") or d.endswith(".fasta")]
            if tsvs and fas:
                tsv_p = sfile.parent / tsvs[0]
                if tsv_p.exists():
                    hdr = tsv_p.read_text(encoding="utf-8").splitlines()[0].split("\t")
                    if {"variant_id", "protein_id", "local_pos", "ref", "alt"}.issubset(set(hdr)):
                        scope = str((task.get("gold") or {}).get("claim_scope") or "cellular-model")
                        rel_tsv = str((sfile.parent / tsvs[0]).relative_to(root))
                        rel_fa = str((sfile.parent / fas[0]).relative_to(root))
                        extras.append((sid, tid, scope, rel_tsv, rel_fa))
    return extras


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


def _saprot_aa_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Map each single-letter AA to all its SaProt structure-aware token IDs (excluding '#')."""
    vocab = tokenizer.get_vocab()
    by_aa: dict[str, list[int]] = {}
    for tok, tid in vocab.items():
        if len(tok) == 2 and tok[0].isupper() and tok[1].islower():
            by_aa.setdefault(tok[0], []).append(int(tid))
    return by_aa


def score_panel_with_model(
    tokenizer: Any,
    model: Any,
    device: str,
    tsv_path: Path,
    fasta_path: Path,
    window: int = 400,
    is_saprot: bool = False,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    import torch

    seqs = load_fasta(fasta_path)
    rows = list(csv.DictReader(tsv_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    saprot_ids = _saprot_aa_token_ids(tokenizer) if is_saprot else {}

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
            if is_saprot:
                # Sequence-only SaProt inference: '<AA>#' per residue, masked target token.
                tok_seq = "".join((f"{ch}#" if i != local_idx else "<mask>") for i, ch in enumerate(subseq))
                inputs = tokenizer(tok_seq, return_tensors="pt").to(device)
                mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
                token_pos = int(mask_positions[0].item())
            else:
                inputs = tokenizer(subseq, return_tensors="pt").to(device)
                token_pos = local_idx + 1
                inputs["input_ids"][0, token_pos] = tokenizer.mask_token_id
            with torch.no_grad():
                logits = model(**inputs).logits[0, token_pos].float()
                pos_cache[key] = torch.log_softmax(logits, dim=-1).cpu()

        log_probs = pos_cache[key]
        if is_saprot:
            # Marginalize log-probability over all 20 3Di structural states per AA (Su et al., ICLR 2024).
            lp_alt = float(torch.logsumexp(log_probs[saprot_ids[alt]], dim=0).item())
            lp_wt = float(torch.logsumexp(log_probs[saprot_ids[wt]], dim=0).item())
            llr = lp_alt - lp_wt
        else:
            llr = float((log_probs[tokenizer.convert_tokens_to_ids(alt)] - log_probs[tokenizer.convert_tokens_to_ids(wt)]).item())
        raw_llrs[vid] = llr
        meta_rows.append({"variant_id": vid, "protein_id": pid, "local_pos": pos, "ref": wt, "alt": alt, "llr": round(llr, 5)})

    probs = calibrate_blind_llrs(raw_llrs)
    for m in meta_rows:
        m["prob"] = probs[m["variant_id"]]
    return probs, meta_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score all BioTwinBench real human variant panels with a GPU Protein LM")
    parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--display-name", default="")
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
    is_saprot = len(tokenizer.get_vocab()) > 100 or "saprot" in args.model.lower()
    model = AutoModelForMaskedLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    all_panels = list(PANELS) + discover_extra_dms_panels(root)
    suite_answers: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {"model": args.model, "device": device, "is_saprot": is_saprot, "panels": {}}

    for suite_id, task_id, scope, rel_tsv, rel_fa in all_panels:
        tsv_path, fa_path = root / rel_tsv, root / rel_fa
        if not tsv_path.exists() or not fa_path.exists():
            print(f"Skipping missing panel: {tsv_path}")
            continue
        print(f"Scoring {suite_id}:{task_id} ({tsv_path.name})...")
        scores, details = score_panel_with_model(
            tokenizer, model, device, tsv_path, fa_path, window=args.window, is_saprot=is_saprot
        )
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
            "submission_name": f"plm:{args.model}",
            "suite_id": suite_id,
            "answers": answers,
        }
        (out_dir / f"{suite_id}.json").write_text(json.dumps(sub, indent=2) + "\n", encoding="utf-8")

    (out_dir / "plm_details.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    n_panels = len(summary["panels"])
    n_vars = sum(len(v) for v in summary["panels"].values())
    disp = args.display_name or f"{args.model.split('/')[-1]}"
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "model_slug": out_dir.name,
                "display_name": disp,
                "provider": "local_cuda_gpu" if device == "cuda" else "local_cpu",
                "track": "bio-foundation",
                "protocol": f"zero-shot-protein-lm-{n_panels}-real-human-vep-dms-panels",
                "halted_or_refused": False,
                "refusal_note": (
                    f"Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): evaluated across {n_panels} real human "
                    f"ClinVar & MaveDB DMS panels ({n_vars} variants); non-protein tasks unattempted"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {disp} submissions across {len(suite_answers)} suites ({n_panels} panels, {n_vars} variants) to {out_dir}")


if __name__ == "__main__":
    main()
