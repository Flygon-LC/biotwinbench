# BioTwinBench Prospective & Sealed Wet-Lab Holdout Protocol (v0.5 -> v1.0)

## Why Sealed Prospective Holdouts Matter
Any benchmark built solely on already-published biological datasets (`GTEx`, `MaveDB`, `ClinVar`, `COSMIC`, `NHANES`, `RCSB PDB`) eventually faces training-corpus contamination and database lookup risk. Even when non-biological shortcuts are mathematically blocked (`biotwinbench audit: high=0, medium=0`), the definitive gold standard — pioneered by **CASP**, **CAGI**, **Open Aging Bench** prospective tasks, and **Kaggle private leaderboards** — is **prospective, unpublished wet-lab assay holdouts** where no model on Earth can have seen the answer before submission close.

BioTwinBench v0.5 ships production-ready cryptographic infrastructure (`biotwinbench/sealed.py`) and Kaggle private-split export (`biotwinbench export-kaggle --private-split`) so partner laboratories and grant-funded assay campaigns plug directly into the existing deterministic grader.

---

## 1. Cryptographic Commitment & Grading Lifecycle

1. **Wet-Lab Generation (Unpublished):** Partner lab executes a pre-registered assay (below) and delivers raw replicate measurements + QC metadata to the benchmark steward before manuscript preprint or public repository deposit.
2. **Pre-Submission Cryptographic Seal (`biotwinbench seal`):**
   ```bash
   biotwinbench seal <suite_id> -o sealed_releases/<suite_id>_prospective_2027 \
     --key-env BTB_SEAL_KEY --reveal-date 2027-09-01
   ```
   - Releases ONLY `public_blind_packet/` (gold-stripped prompts + input FASTA/PDB/covariates) and `commitment.json` (SHA-256 Merkle root over both public inputs and salted hidden gold labels).
   - Stores the encrypted answer key in `sealed_gold.btbseal` (pure-stdlib HMAC-SHA256-CTR Encrypt-then-MAC; key held offline by steward or Kaggle private evaluation runner).
   - Because each gold leaf includes an encrypted random salt (`commitment_salt`), `commitment.json` cannot be dictionary-attacked prior to reveal, while cryptographically proving after reveal that zero labels were altered post-submission.
3. **Blind Model Submission Window:** Frontier LLMs, protein/genome foundation models (`ESM-2`, `Evo 2`, `AlphaMissense`, `AlphaFold 3`), and hybrid agents submit timestamped JSON predictions (`submission_sha256` logged publicly before wet-lab reveal).
4. **Key Reveal & Independent Audit (`biotwinbench grade-sealed`):**
   ```bash
   biotwinbench verify-sealed sealed_releases/<suite_id>_prospective_2027 --key-env BTB_SEAL_KEY
   biotwinbench grade-sealed sealed_releases/<suite_id>_prospective_2027 submission.json --key-env BTB_SEAL_KEY
   ```
   Every third party can independently verify the Merkle root and reproduce exact leaderboard scores to 6 decimal places.

---

## 2. Priority Grant-Funded Sealed Wet-Lab Assay Campaigns (Impetus / Kaggle / Snorkel)

| Campaign ID | Biological Axis | Target Assay & Scale | Blinding & Matching Controls | Target Grader Metrics |
|---|---|---|---|---|
| **WL-01 (`TERT`/`POT1`/`TPP1`)** | L0 Telomere Maintenance | 500 novel missense & double-mutant epistasis variants in human `TERT` TEN/RT domains and `POT1` OB1/OB2 (TRAP + direct primer-extension RAP + shelterin pull-down in triplicate) | Strictly exclude all ClinVar/gnomAD-annotated clinical variants; balance neutral vs LoF vs GoF on AA substitution, hydropathy, and solvent burial; anonymize mutant IDs via salted SHA-256 | `AUROC`, `AUPRC`, `Brier`, per-domain `min_group_auroc`, double-mutant epistasis Spearman $\rho$ |
| **WL-02 (`POLE`/`POLD1`/`POLG`)** | L0 Polymerase Fidelity | 400 novel exonuclease-flanking & fingers/palm variants assayed via duplex-sequencing mutator rate + stopped-flow pre-steady-state `k_pol`/`k_exo` + `dNTP`/rNTP imbalance | Distinguish catalytic-dead vs hyper-mutator vs steric-gate rNTP-incorporating vs neutral variants; verify 0/670 single-feature shortcut pass | Multi-class accuracy + `AUROC`/`AUPRC`/`Brier` + kinetic rate conservation |
| **WL-03 (Human Primary Senolytic Matrix)** | L3 Cellular Senescence & L4 Toxicity | 8×8 dose-response & pairwise drug matrix across primary human lung fibroblasts, endothelial cells, hepatocytes (LSEC), and platelets (viability, SA-β-gal, SASP IL-6/IL-8, platelet apoptosis) | Hold out 30% of pairwise drug combinations + unseen primary donor lines; include 10% hidden split-aliquot QC replicates and batch plates | Held-out viability/SASP RMSE, platelet-sparing selectivity ordering, zero overclaim violations |
| **WL-04 (Longitudinal Human Multi-Organ Holdout)** | L4–L5 Clinical Digital Twin | Prospective 2–5 year follow-up wave of multi-organ clinical labs (renal eGFR, hepatic, arterial PWV, CBC/RDW, epigenetic clock, clonal hematopoiesis VAF) held out chronologically | Chronologically sealed follow-up wave (`T_future > T_close`); age-matched risk subsets so chronological age alone gets `AUROC ~ 0.50` | Competing-risks Aalen–Johansen calibration Brier, age-matched AUROC, `predictive-not-surrogate` scope |

---

## 3. Kaggle Benchmarks Private-Split Integration
Export any suite with `--private-split` to generate a Kaggle Benchmarks SDK script that loads hidden labels strictly from a server-side secret path (`os.environ["BTB_PRIVATE_GOLD_PATH"]` or sealed vault) rather than embedding gold dicts inside the public notebook source:
```bash
biotwinbench export-kaggle wholebody_organs --private-split -o exports/wholebody_organs_kaggle_private.py
```
