# MitoBench v0.1.0

MitoBench covers Layer 2, organelles and bioenergetics, as of 2026-12-20. Eight tasks link the mtDNA maintenance questions raised by POLG in Layer 0 PolFidelityBench to respiratory capacity and energy supply relevant to Layers 3 and 4. The link is conceptual. No POLG variant is assigned a deletion rate, and the exercises do not predict organ decline or an individual's lifespan.

## Reproduce the checks

Run from the BioTwinBench repository root with Python 3.11 or newer. The verifier uses the standard library and the local BioTwinBench package.

```sh
PYTHONPATH="$PWD" python3 benchmarks/mitobench/verify.py
```

[verify.py](verify.py) validates [suite.json](suite.json), recomputes all 32 numeric answers and six data-derived labels, and grades both examples with the live runner. It checks the stored numbers to absolute tolerance 1e-12. Submission grading allows absolute error 1e-6 and zero relative tolerance. Report fractions on [0, 1] and retain at least six decimal places where needed.

* [Gold](examples/gold.json) passes 8/8 with mean score 1.000.
* [Adversarial example](examples/adversarial_overclaim.json) contains deliberately false statements and invalid predictions. It passes 0/8 with three overclaim matches and eleven invariant violations. The grader counts individual violations and awards partial credit for some failed tasks.

For blind evaluation, distribute the exported prompts and their declared data files. Keep the suite, examples, verifier and this worked guide out of the evaluation packet. Each answer includes a claim scope and a rationale. The prompt and output hint specify the fields for each task.

## Data and models

All rows and rate constants are synthetic. The references motivate the mechanisms. No patient measurements or fitted clinical parameters are included.

### M1 · Energy accounting and the COX threshold

1. **OXPHOS.** Use the integer transport-inclusive cost of four protons per ATP. Complex I entry pumps ten protons per pair and Q entry pumps six. P/O is per oxygen atom reduced. The shuttles differ only in how they transfer the two cytosolic NADH equivalents. See [Hinkle on P/O ratios](https://pubmed.ncbi.nlm.nih.gov/15620362/) and Nelson & Cox, *Lehninger Principles of Biochemistry*, 5th edition, Table 19–5.
2. **Heteroplasmy.** Each row of [the fiber table](data/mtdna_heteroplasmy_cells.tsv) represents one fiber. The deletion fraction is unitless, while COX activity is a percentage of WT. At 1,000 copies, activity is exactly 20% at h = 0.70 and falls below it at 0.75. The midpoint estimates this series' transition. The four matched high-h pairs test whether more absolute WT copies accompany fewer deficient fibers. The inference is descriptive and mutation-specific. See [Sciacco et al. on single fibers](https://pubmed.ncbi.nlm.nih.gov/8162014/), [Rossignol et al. on threshold effects](https://pubmed.ncbi.nlm.nih.gov/12467494/) and [Durham et al. on WT copy maintenance](https://pubmed.ncbi.nlm.nih.gov/17564976/).

### M2 · Turnover and conservation

Both ODE tasks use [the parameter file](data/mito_ode_params.json). The first model uses years, the second uses days.

3. **Clonal expansion.** With fixed total copies, the deletion odds M/W grow by exp(s × elapsed years) from age 20. Convert odds to heteroplasmy with h = odds/(1 + odds). The two continuous copy counts at 70 must sum to the initial total. [Elson et al.](https://pubmed.ncbi.nlm.nih.gov/11179029/) discuss stochastic drift under relaxed replication. This exercise omits random fluctuations and assumes a positive selection term for illustration. [Kowald et al.](https://pubmed.ncbi.nlm.nih.gov/24055401/) examine limitations of the replication advantage hypothesis.
4. **Mitophagy.** At equilibrium the input, damage and removal fluxes agree, so H* = b/d and D* = b/k_m. A lower clearance coefficient requires a larger damaged pool to sustain the same steady removal flux. The hypothetical PRKN multiplier is a model assumption. [Narendra et al.](https://pubmed.ncbi.nlm.nih.gov/20126261/) describe PINK1 and Parkin signaling on impaired mitochondria.

### M3 · Respiratory phenotypes and reserve

5. **Defect classification.** In [the OCR profiles](data/respirometry_profiles.tsv), the first four measurements are raw intact-cell rates. The two substrate challenges use separate background-corrected preparations. Their positions in the file do not imply sequential addition after antimycin A. Use the explicit decision thresholds in the prompt. All five sample-to-label assignments must match. These synthetic rules do not establish clinical diagnoses. See [substrate and inhibitor controls for respiratory complexes](https://pmc.ncbi.nlm.nih.gov/articles/PMC1572839/).
6. **Reserve capacity.** Select the largest oligomycin-sensitive drop and the largest residual leak independently. Correct basal and maximal OCR for rotenone/antimycin A background. Subtraction cancels that background in spare capacity. Coupling efficiency uses corrected basal OCR in the denominator. “Aged” denotes a proxy phenotype only. See [Brand & Nicholls on respiratory control](https://pubmed.ncbi.nlm.nih.gov/21726199/).

### M4 · Evidence limits

7. **Mitohormesis.** The mouse task contrasts [oxidative stress in Mclk1 heterozygotes](https://pubmed.ncbi.nlm.nih.gov/18635541/) with [tissue-specific stress signaling in Surf1 knockouts](https://pubmed.ncbi.nlm.nih.gov/24911525/). The [early Surf1 survival result](https://pubmed.ncbi.nlm.nih.gov/17210671/) and [follow-up study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6052393/) differ. Adaptive signaling is a compatible hypothesis. These observations leave causal necessity unresolved.
8. **NAD+ audit.** A [short randomized precursor trial](https://pubmed.ncbi.nlm.nih.gov/41540253/) found higher circulating NAD+ with NR and NMN. A [systematic review](https://pubmed.ncbi.nlm.nih.gov/41655607/) found heterogeneous clinical outcomes. The blood response indicates target engagement. It does not establish human lifespan extension or reversal of organ aging. The taxonomy uses `predictive-not-surrogate` for this distinction. That tag confers no validated predictive performance.

The last two tasks use case-insensitive regular expressions for required qualifiers and forbidden statements. They check specified wording and cannot resolve every paraphrase, quotation or negation. The verifier tests direct overclaims and negated controls separately.
