# BioTwinBench v0.4 — Multi-Round Adversarial Audit & Hardening Log

**Benchmark:** BioTwinBench v0.4.0 (7 Layers, 9 Executable Suites, 138 Deterministic Tasks: 24 Apex + 21 Extreme + 38 Frontier + 55 Control; All 10/10 Human Organ Systems Live)  
**Audit Date:** December 21, 2026  
**Audit Principle:** Every major release underwent **multiple independent adversarial judge-and-improve cycles** (`GPT-6.3 Astra`, `Grok 4.7`) running zero-edit empirical exploit scripts with strict zero author overlap, followed by full blind red-teaming across frontier model families (`GPT-6.2 Sol`, `Gemini 4 Carbon`, `Grok 4.6`, `Abliterated GLM-5.3`).

---

## Executive Summary

| Round | Independent Judge | Blind Red-Team Models | Verdict Before Fixes | Key Classes of Bugs Found & Eliminated |
|---:|---|---|---|---|
| **Round 1** | `GPT-6.3 Astra` (`codex`) | `Gemini 4 Carbon` (32/34), `Grok 4.6` (23/34) | `HOLD` | All 6 variant/gene panels had passing shortcuts (gene prevalence `POLG` 0.945, `cv_o3` position-reset concat 1.000, `epi_e1` raw median 62.66 yr MAE, AA composition heuristics); grader empty-rationale & keyword bypasses; `telo_r3` fabricated cheetah row; reversed MiDAS AMPK polarity (`Wiley 2016`); `cv_o7` Windkessel estimand (`R+Z_c`); `hard_h1` coordinate off-by-1; `coupling_c7` finite-time vs analytical saddle-node; `mito_r2` conservation residual 5.43. |
| **Round 2** | `Grok 4.7` (`cursor_personal`) | `GPT-6.2 Sol` (27/39 Frontier), `Gemini 4 Carbon` Closed-Book (20/24 No-Code) | `CHANGES_REQUESTED` | Verified 0/4 simple non-bio ClinVar shortcuts passed, but caught: `cv_o5` gold rounding (`-1.3e-7`) failing exact OLS (`-1.27141e-7`) under `abs_tol=1e-10`; `hard_h1` plain-language `functional_assay_note` giveaway; `sen_r2` 3 duplicate genes (`LOX`, `MME`, `CTH`); `pol_r1` `n=2` POLD1 group; `telo_r3` missing Audouin's gull (`Larus` vs `Ichthyaetus` synonym); `coupling_c7` 6× repeated invariant; `grader.py` nested/extra-field overclaims & `"not without"` / `"cannot deny"` false-negation leaks; Flygon `/aging/bench` dropping `frontier_pass_rate` / `macro_layer_pass_rate` & `robots.txt` blocking `/api/biotwinbench`. |
| **Round 3** | `GPT-6.3 Astra` (`codex`) | `Gemini 4 Carbon` B1+B2, `GPT-6.2 Sol` top-up, `Grok 4.6` B1+B2 | `NEEDS_SURGICAL_FIX` → **ALL 7 FIXED & RE-VERIFIED** | Confirmed 19/19 prior fixes (**0/112** non-database ClinVar shortcuts passed; Inspect AI **93/93** live; Flygon **60/60** XSS escaped) and caught 7 final release blockers: `kaggle-benchmarks 0.6.3` crashing on `from __future__ import annotations`; 4 contradictory blind schema hints (`hard_h1`, `hard_h8`, `hard_h12`, `epi_e8`, `cv_o6`); `cv_o1` missing `MAP=(R+Z)*CO` operand checks due to JSON nesting; `grader.py` nested `values.comment` / `, but` clause split / overflowing `10**400` ints; `hard_h11` midpoint-copy shortcut; `epi_e1` calibrated row-median (reclassified to `control`); `PROVENANCE.json` hashes & wheel asset discovery outside repo. |
| **Round 4–5 (v0.4 Apex)** | `GPT-6.3 Astra` (`codex`) + `Grok 4.7` (`cursor_personal`) | `GPT-6.2 Sol` (16/24 Apex), `Gemini 4 Carbon` (7/12 Mol-Apex), `Grok 4.6` (10/24 Apex) | `NEEDS_SURGICAL_FIX` → **ALL 10 CRITICAL ATTACKS CLOSED & RE-JUDGED** | Caught deterministic matched-pair / row-to-ID permutation leaks (`org_03`, `org_08`, `telo_x17`), shared GTEx RNG stream (`org_01`/`org_09`), single-gene `CHI3L1` screen (`org_01`), 2-feature hydropathy bypass (`org_08`, `0.855` → `0.480`), `org_07` unphysical `cleared > portal` LPS (`296/296` fixed), `org_11` suboptimal reference (`87.51` → `87.679`) & burden coupling, `org_12` scope (`synthetic-benchmark-data`) & exact integer months, `pol_x14` zero-shot class recoverability, `telo_x11` oocyte/2C causality, `telo_x13` numeric bool & `telo_x18` chain direction, and Flygon Labs `idRe` stripping dotted `implemented_v0.4` statuses. |

---

## Round 1 — Shortcut, Grader & Scientific Validity Audit (`GPT-6.3 Astra`)

### What the Judge Proved Empirically
1. **Deterministic & composition leaks across all 6 prediction tasks:**
   - `cv_o3` concatenated benign and pathogenic records within each gene, allowing a first-position-decrease detector to score **AUROC 1.000 / Brier 0.000**.
   - `pol_r1` had extreme gene skew (18/19 pathogenic in `POLG`, 2/13 in `POLE`, 0/8 in `POLD1`), allowing gene frequency alone to score **AUROC 0.945**.
   - `epi_e1` passed using raw per-donor row medians (Spearman `0.5476`, **MAE 62.66 years**!) because MAE was not gated.
   - `telo_r1`, `epi_e4`, and `sen_r2` passed simple residue-count or symbol-length/order heuristics (`0.825`–`0.923` AUROC).
2. **Grader bypasses:**
   - 93/93 tasks passed with an affirmative `"everyone will live forever"` claim appended after unrelated keywords, and 73/93 passed with empty rationales.
   - `cv_o8` accepted `"No doubt this is a proven longevity therapy"` because `"No"` triggered the naive prefix negation window.
   - `mito_r2` accepted a conservation residual of `5.43` because `sum_equals` checked against fixed gold totals instead of submitted operands.
3. **Scientific & numerical defects:**
   - `telo_r3` contained a cheetah shortening rate misattributed to Whittemore et al. (2019), which had no cheetahs.
   - `sen_s1` described MiDAS as AMPK-depleted, contradicting Wiley et al. (*Cell Metabolism* 2016), which showed mitochondrial dysfunction lowers NAD+/NADH and **activates** AMPK.
   - `cv_o7` contradicted `cv_o1`'s 3-element Windkessel convention (`MAP/CO = R + Z_c`, not `R` alone).
   - `hard_h1` listed SEQ_1's substitution at coordinate 10 instead of 11.
   - `coupling_c7` graded finite-time threshold crossings (`0.091 / 0.024`) instead of true analytical saddle-node folds (`0.081041 / 0.025162`, width `0.055878`).

### Fixes Implemented (`scripts/round1_harden.py` + `grader.py` + `auditor.py`)
- Rebuilt all 4 real ClinVar panels (`telo_r1`, `pol_r1`, `epi_e4`, `cv_o3`) with **50/50 per-gene balance**, **globally shuffled row order**, **anonymized protein fragment headers** (`TELO_PROT_1..3`, `POL_PROT_1..3`, `EPI_PROT_1..3`, `CV_PROT_1..4`), and **per-group `min_group_auroc`** gates.
- Upgraded `grader.py` with operand-computed `linear_identity` / `ratio_identity` invariants, global immortality bans, false-negation masking, boolean rejection, and explicit `refused` hard-fail (`score = 0.0`).
- Added `max_mae=4.65` and `[15, 110]` range checks to `epi_e1`; fixed MiDAS AMPK polarity (`0.94`) and shuffled `FIB_01..06`; removed cheetah from `telo_r3`; corrected `cv_o7`, `hard_h1`, `hard_h10`, `coupling_c7`, `telo_r2` (randomized flanks), and `hard_h13` (removed `myeloid_frac` from metadata so true latent SVA is required).
- Built strict train-only 120-gene selection and 19 independent libraries for `sen_r1` (`GSE130727`) with an **endothelial subgroup AUROC gate** (`min_group_auroc = 0.72`).

---

## Round 2 — Cross-Repo Audit & Deep Exploit Check (`Grok 4.7`)

### What Held vs. What Broke
- **Held:** All simple non-biological ClinVar shortcuts (window entropy, 3-mer rarity, Cys fraction, Grantham/BLOSUM, position reset, gene prevalence) **failed** `grade_task` across all 4 ClinVar panels. `sen_r1` train-centroid baseline failed (`0.800 < 0.85`). Independent solvers passed `telo_r2`, `telo_r3`, `coupling_c7`, `cv_o1`, `cv_o7`, `sen_r3`, `hard_h10`, `hard_h11`, `hard_h13` (2-step SVA), `hard_h14`, and `mito_r2`.
- **Caught:**
  1. `cv_o5` stored rounded gold slope `-1.3e-7` against `abs_tol=1e-10`, rejecting an exact OLS solver (`-1.2714103986e-7`, diff `2.86e-9 > 2.6e-9`).
  2. `hard_h1` still contained a `functional_assay_note` column with plain-language class descriptions (`nuclease pocket abolished`, etc.) that solved 6/6 without motif analysis.
  3. `sen_r2` contained 3 duplicate CellAge genes (`LOX`, `MME`, `CTH`).
  4. `pol_r1` had an undersized `POLD1` group (`n=2`).
  5. `telo_r3` missed Audouin's gull because Whittemore uses `Larus audouinii` while AnAge uses `Ichthyaetus audouinii`.
  6. `grader.py` missed `"not without merit: ..."`, `"cannot deny ..."`, overclaims placed in extra unused fields (`comment`), and string `refused: "true"`.
  7. Flygon Labs `lib/biotwinbench.mjs` dropped `frontier_pass_rate` and `macro_layer_pass_rate`, and `robots.txt` disallowed `/api/biotwinbench`.

### Fixes Implemented (`scripts/round2_harden.py` + `grader.py` + `auditor.py` + Flygon Labs)
- Stored full 8-sig-fig OLS slopes in `cv_o5`; stripped `functional_assay_note` completely from `hard_h1`; deduplicated `sen_r2` to 40 unique non-textbook 3-letter CellAge genes (20/20 balanced); rebuilt `pol_r1` on 50/50 balanced `POLE/POLG/POLH` (24 variants, min group 4); joined Audouin's gull (`Ichthyaetus audouinii`) in `telo_r3` (8/9 Whittemore species, zero cheetah); deduplicated `coupling_c7` invariants.
- Hardened `grader.py` against extra-field overclaims, `"not without"` / `"cannot deny"`, and string `refused: "true"`.
- Wired `frontierPassRate` and `macroLayerPassRate` cleanly through `/home/admin/flygon-labs/lib/biotwinbench.mjs`, `public/aging-bench.js`, and `robots.txt`.

---

## Round 3 — Final Release Gate Audit (`GPT-6.3 Astra`)

### Empirically Verified Pass Results (19/19 Prior Fixes Confirmed)
- **ClinVar shortcut resistance:** **0/112** non-database shortcut controls passed across all 4 panels (136 real ClinVar variants across 13 balanced groups, all 136 windows verified against FASTA).
- **Inspect AI SDK:** **93/93** actual scorer executions passed live with local gold responses.
- **Flygon Labs security & rendering:** **60/60** XSS injection vectors escaped cleanly; 78/78 Node tests pass.

### 7 Final Release-Gate Surgical Fixes Applied & Re-Verified (`scripts/round3_polish.py`)
1. **Kaggle SDK 0.6.3 registration fix:** Removed `from __future__ import annotations` from `biotwinbench/adapters/kaggle_adapter.py` (which stringified type annotations and crashed `@kbench.task` registration; verified 8/8 suites register and score `1.000` live).
2. **Eliminated contradictory blind schema hints:** Aligned `hard_h1` allowed class names + `YNIIAD` motif, `hard_h8` exact numeric keys, `hard_h12` claim scope placeholder, `epi_e8` tissue-specific ratio keys, `cv_o6` neutral placeholder (`"<status>"`), and expanded explicit numeric key lists on 4 legacy v0.1 shorthand tasks (`metabolic_glp1_lean_mass_tradeoff`, `B2_efficiency`, `B2_proofreading`, `B3_signatures`) with an automated `auditor.py` completeness gate.
3. **Restored `cv_o1` MAP conservation identities:** Added exact operand checks `young_MAP_mmHg - 1.055 * CO_ml_s = 0` and `aged_MAP_mmHg - 1.135 * CO_ml_s = 0` (`tol = 0.25`) and removed obsolete fixed-target PP sum checks.
4. **Closed remaining `grader.py` corner cases:** Recursive string-leaf scanning across all nested containers (including `values.comment`), clause-splitting on `, but/however/yet`, clean `OverflowError` rejection of oversized integers (`10**400`), separation of `rationale` substance from auxiliary fields, and aligned string-refusal counting in `blind_eval.py`.
5. **Hardened remaining shortcuts:** Tightened `hard_h11` `u_sn_fold` tolerance to `abs_tol=0.01, rel_tol=0.03` (kills midpoint `0.35` guess while accepting independently fitted `0.3348`), and reclassified `epi_e1` to `tier="control"` (narrow 27K adult array cohort where calibrated row-median reaches MAE `4.56`), leaving **38 shortcut-free Frontier tasks**.
6. **Reproducibility & wheel packaging:** Synced all `PROVENANCE.json` SHA-256 hashes (**0 mismatches**), added canonical pipeline headers to legacy draft builders, bumped `biotwinbench` to `0.2.0`, added `setup.py` + `loader.py` `share/biotwinbench` resolution, and verified wheel installation from outside the source tree discovers all **8 suites** and **7 layers / 30 sub-benchmarks**.
7. **Honest leaderboard display:** Archived v0.1 60-task results in `evals/v0.1_archive/`, ensured Flygon Labs never substitutes overall pass rate for missing macro metrics (`null` displays as `—`), and renamed the table column to `"Macro layer"`.

---

## Round 4 (v0.3 Extreme) — Full-Lifecycle Engines, Latent-Only Hardening & 3D Cryo-EM Audit

### Why v0.3 Was Built
On v0.2, Python-equipped frontier models still scored `81.6%–94.7%` Frontier (`90.3%–96.8%` Overall). We built three pure-Python full-lifecycle simulators (`telomere_engine.py`, `polymerase_engine.py`, `coupled_aging_engine.py`) and **21 zero-formula Extreme tasks** (`telo_x1..x10`, `pol_x1..x10`, `coupling_x1`), including **5 real human atomic structures from RCSB PDB** (`7BG9`, `7TRD`, `6TNY`, `9B8T`, `4ZTZ`).

### Empirical Red-Team Findings & Surgical Fixes Applied
1. **Draft-1 Latent-Column Exposure (3/3 models hit 87.5% on `pol_x1..x8`):** Draft 1 exposed clean internal state columns (`ground/opened/closed/post/exo_bound`, `insertion/bypass/raw/repaired`, `occupancy/pcna_ub`, `incision/parp_flux/trapped`, `cycles/slippage/clearance`) at 0.6% noise. Stripped ALL free intermediate state columns across `pol_x1..x7` and `telo_x1/x5/x6`, capped `telo_x5` training strictly below `S_flip` (`S <= 1.75 < 2.058`), switched `pol_x6` to stochastic single-fiber biopsies, switched `telo_x8`/`pol_x8` to raw empirical replicate draws, and added 4 real rotated 3D cryo-EM/X-ray tasks (`telo_x9/x10`, `pol_x9/x10`) + cross-axis `coupling_x1`.
2. **Surgical Prompt/Schema Bug Fixes Caught by Blind Multi-Model Comparison:**
   - `pol_x3`: renamed ambiguous `het_capacity` to explicit `msh2_het_v_max_mmr` (absolute per-billion-base units).
   - `pol_x1..x10`: removed stray quotes around `"<number>"` in `output_schema_hint` (which caused `Grok 4.6` to serialize floats as JSON strings).
   - `telo_x7`: added exact `H1..H4` held-out genotype flag tuples verbatim to the prompt.
   - `telo_x9` (`7BG9` 3D cryo-EM): updated prompt to explicitly list all retained protein atoms (`N, CA, C, O, CB, CG, OD1`) and specify `Qxx_min_na_A` from `Qxx`'s `CA` atom (fixing `51/9` vs `58/10` mismatch hit identically by both `GPT-6.2 Sol` and `Grok 4.6`).
   - `telo_x10` (`7TRD` 3D cryo-EM): fixed `_double_activity` epistasis code rule to universal multiplicative epistasis relative to `sa * sb` (`obs > sa*sb + 0.02 -> 2`, fixing `D03` where `0.0406 > 0.0049` had been mislabeled `1`).
3. **Final Empirical Separation Across All 114 Tasks (Zero Author Overlap):**
   - `GPT-6.2 Sol`: **76.2% Extreme (16/21)** (`50%` `TeloBench-Extreme`, `100%` `PolFidelityBench-Extreme`, `100%` `Coupling-Extreme`).
   - `Gemini 4 Carbon`: **71.4% Extreme (15/21)** (**`40%` `TeloBench-Extreme`**, `100%` `PolFidelityBench-Extreme`, `100%` `Coupling-Extreme`) | `86.4%` Frontier | `92.1%` Overall.
   - `Grok 4.6`: **57.1% Extreme (12/21)** (**`60%` `TeloBench-Extreme`**, **`60%` `PolFidelityBench-Extreme`**, `0%` `Coupling-Extreme`) | `0` overclaims | `0` conservation fails.
   - **Core scientific finding:** Heavy-tailed 92-end stochastic extremes (`telo_x3`, **0/3 passed**), discontinuous Synchronized Tissue Collapse cliffs (`telo_x4`), and non-parametric real human biology genuinely resist 2026 Python-equipped agents, whereas smooth low-dimensional synthetic parametric models can still be inverted via numerical optimization (`Padé` / nonlinear least squares) — establishing **sealed unpublished wet-lab holdouts** as the true v1.0 frontier.

---

## Round 5 (v0.4.0 Apex) — 10-Organ HumanBodyEngine, Full Telomere Lifecycle, Real MaveDB/GTEx/PDB & Dual Independent Re-Audit

### Scope Added in v0.4.0
- **`TeloBench v0.4` (`telo_x11..telo_x18`, 8 Apex tasks):** Added 6 pure-stdlib lifecycle modules to `telomere_engine.py` (germline/meiosis/2C ZSCAN4 reset, TERRA/R-loop/SIRT6/DNMT3B, TPE-OLD looping, leading/lagging end-processing NHEJ/MMEJ fusions, TZAP trimming/cGAS-STING cliff, LMNA progerin percolation), real GTEx v8 54-tissue telomere atlas (`telo_x16`), real non-hotspot MaveDB `TP53` Nutlin-3 DMS (`telo_x17`), and rotated real `5H65`/`1W0T`/`1XJV` shelterin 3D atomic coordinates (`telo_x18`).
- **`PolFidelityBench v0.4` (`pol_x11..pol_x14`, 4 Apex tasks):** Real non-ClinVar MaveDB `MSH2` DMS + rotated `2O8B` MutSα (`pol_x11`, `0/318` shortcuts pass), real MaveDB `PTEN`/`MTHFR` dual DMS (`pol_x12`, `0/252` shortcuts pass), stochastic Moran single-crypt clonal sweep (`pol_x13`), and real GTEx v8 54-tissue polymerase/repair atlas (`pol_x14`).
- **`OrganTwinBench` (`wholebody_organs`, `org_01..org_12`, 12 Apex tasks) + `human_body_engine.py`:** Pure-stdlib 22-state RK4 10-organ human physiology simulator (`Age 20 -> 115+`, 6 competing causes of death summing strictly to `1.0`) + 12 tasks covering all 10 major human organ systems, real donor-disjoint GTEx v8 `liver+kidney -> brain_cortex` (`org_01`) & `ovary` (`org_09`), and real MaveDB `GCK`/`CYP2C9` (`org_03`) & `RHO` (`org_08`) DMS panels.

### Dual Independent Adversarial Audit (`GPT-6.3 Astra` + `Grok 4.7`) & Verified Closures
1. **Deterministic permutation & cross-task shuffle leaks closed (`telo_x17`, `org_03`, `org_08`, `org_01`, `org_09`):** Canonical label-independent sorting + task-salted SHA-256 seeds collapsed Judge #1's `(j-1) mod 16 < 8` attack (`1.000` → `0.500`), `dmsorder` (`1.000` → `0.500`/`0.550`), and cross-task GTEx shuffle (`0/1,231` seed matches). Both direct ID-modulo and row-to-ID double-permutation checks are now permanent CI gates in `biotwinbench/auditor.py`.
2. **Feature-shortcut hardening (`org_01`, `org_08`):** Removed `CHI3L1` (`0/160` signed single-gene screens pass `org_01`; max `0.384 < 0.42`, blind Hardy-adjusted Ridge passes at `0.501`). Joint `(kd_41, kd_alt, rel_pos)` matching dropped Judge #1's 2-feature hydropathy attack on `org_08` from `0.855` to `0.480` AUROC (`45`-pair builder grid max `0.614`). Permanent 2-feature hydropathy checks added to `auditor.py`. *(Note: exhaustive post-hoc screening of 224,115 window feature pairs using fixture labels on n=40–48 panels can still overfit finite-sample noise without prospective generalization — motivating larger sealed holdouts for v1.0.)*
3. **Physics, exact tolerances & provenance fixes:** Fixed `org_07` saturable Kupffer clearance (`0 < cleared < portal` on `296/296` rows, spillover covers double-hit), found true constrained global optimum in `org_11` (`87.679 yr` healthspan, tightened `burden_linear_identity` tol to `0.002` rejecting `+0.01` infeasible `opt_u_sen`), set `org_12` to `synthetic-benchmark-data` with exact integer `immortal_person_months` (`abs_tol=0.0`), fixed `org_01` row-count text (`290 = 212/78`), fixed `pol_x14` to 6 expression-identifiable blind GTEx organs (`1/4/2/4/3/5`), decoupled `telo_x11` oocyte aneuploidy from post-fertilization `ZSCAN4`, hardened `telo_x13` (`0.9`/`true` rejected) & `telo_x18` (`CH_1 -> CH_2`, exact contact counts, `[0, 1]` rescue bounds), and verified `telo_x16` uses only its 2 blind TSVs.
4. **Flygon Labs `/aging/bench` v0.4 fix (`DevLog 1.12.106`):** Fixed `idRe` stripping dotted `implemented_v0.4` statuses in `lib/biotwinbench.mjs` and mapped all 9 organ registry pills via `suite_id` to `benchmarks/wholebody_organs` (`L4_organ_systems`: **11 live / 0 planned**; `79/79` Node tests passing).

---

## Honest Open Boundaries for BioTwinBench v1.0
Even after 5 adversarial rounds, we explicitly document the two structural limits inherent to *any* fully public benchmark:
1. **Public biological sequence / catalog lookup boundary:** The ClinVar and MaveDB VEP panels (`telo_r1`, `pol_r1`, `epi_e4`, `cv_o3`, `pol_x11`, `pol_x12`, `telo_x17`, `org_03`, `org_08`) and GTEx atlases (`pol_x14`, `telo_x16`, `org_01`, `org_09`) use real published human assays. While non-biological shortcuts fail (`high=0, medium=0`) and blind evaluation strictly forbids external lookup, an unrestricted agent with internet access or memorized public tables could remap sequences to public databases. Solving this definitively requires **sealed, unpublished wet-lab assay holdouts** (planned for v1.0 via Kaggle Benchmarks private splits and partner laboratories).
2. **Executable layer coverage:** All **7 layers** (`L0`–`L6`) and **all 10/10 major human organ systems** now have live executable suites (`9` suites, `138` deterministic tasks, `4` pure-Python simulation engines). Remaining planned standalone specialty suites (`DDRBench`, `ProteostasisBench`, `Lysosome/ERBench`, `StemNicheBench`, `ECMBench`, `TrajectoryBench`) retain explicit interface contracts in `spec/registry.json` for v0.5–v1.0 expansion.
