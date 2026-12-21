# PolFidelityBench v0.1

PolFidelityBench is a Layer 0 BioTwinBench suite on polymerase fidelity. Its 14 tasks connect enzyme function to error burden, then ask what somatic measurements can establish about aging. The release identifier is `0.1.0` and the benchmark snapshot date is 2026-12-20.

| Family | Tasks | Evidence and outputs |
| --- | ---: | --- |
| B1 · human_polymerase_mutator_variants | 5 | Four classifications and one ranking using human genetics, enzyme assays, yeast reporters and a mouse model |
| B2 · kinetics_fidelity_epistasis | 5 | Two numeric tables and three computations covering selectivity, editing, replication burden and interactions |
| B3 · somatic_mutagenesis_aging | 4 | Three computations on signatures, species and sequencing, plus one claim-scope audit |

## Running the checks

From the repository root, run these commands with Python 3.11 or later. All data and grading inputs are local. No third-party packages are needed.

```sh
python3 benchmarks/polfidelitybench/verify.py
python3 - <<'PY'
from biotwinbench.loader import load_suite
from biotwinbench.runner import check_suite_examples
from biotwinbench.schema import validate_suite_dict

suite, _ = load_suite("polfidelitybench")
assert not validate_suite_dict(suite)
reports = check_suite_examples("polfidelitybench")
for name, report in reports.items():
    print(name, report.passed_tasks, report.total_tasks, report.mean_score,
          report.overclaim_count, report.conservation_failure_count)
assert reports["gold"].passed_tasks == 14
bad = reports["adversarial_overclaim"]
assert bad.passed_tasks == 0 and bad.overclaim_count >= 2 and bad.conservation_failure_count >= 2
PY
```

[verify.py](verify.py) recomputes all 79 numeric values, eight ranking scores and eight binary labels. It uses rational arithmetic for the tabulated decimal inputs and exact elimination for the mixture system. Transcendental functions, square roots, regressions and the final JSON numbers use Python floating point. The script checks the stored key to a relative tolerance of 1e−14 and compares the example against that key. It also checks the signature label and family sizes.

## B1 · Variant evidence

[PolED, Tsarin and Shcherbakova (2025)](https://doi.org/10.1093/database/baaf076) organizes functional results by assay and model. The task labels summarize the specified evidence. They are unsuitable for clinical interpretation.

- Human POLE P286R, V411L, S459F and L424V illustrate proofreading-associated mutators. Editing can be impaired while synthesis continues. The P286R yeast counterpart can even show enhanced synthesis in [Xing et al.](https://pubmed.ncbi.nlm.nih.gov/30670691/). [Allele identity and mismatch repair](https://pmc.ncbi.nlm.nih.gov/articles/PMC8177757/) affect what a particular system reveals. [Palles et al.](https://doi.org/10.1038/ng.2503) describe inherited POLE L424V and POLD1 S478N. The benign controls follow the [2023 germline classification study](https://doi.org/10.1186/s13073-023-01234-y).
- PolED distinguishes [reduced editing measured for S478N](https://poled-db.org/S478N/31) from [the inference for D402N](https://poled-db.org/models/D402N), supported by catalytic-site identity and a yeast mutator phenotype. [Weedon et al.](https://doi.org/10.1038/ng.2670) report loss of polymerase activity for POLD1 S605del. Loss of synthesis alone gives no basis for assigning a hypermutator phenotype.
- The human POLG task uses biochemical evidence for [A467T](https://pubmed.ncbi.nlm.nih.gov/16024923/), [isolated W748S](https://doi.org/10.1093/hmg/ddl424) and [G848S](https://doi.org/10.1074/jbc.M109.011940). The prompt fixes the W748S assay because [other preparations yielded different results](https://pmc.ncbi.nlm.nih.gov/articles/PMC2860656/). The [PolgA D257A study](https://doi.org/10.1038/nature02517) concerns mice.
- [yeast_reporters.tsv](data/yeast_reporters.tsv) transcribes a subset of median CanR and His+ rates in units of 10⁻⁸ from [Barbari et al., File S1, Table S3](https://doi.org/10.1534/g3.118.200042). P286H in this table is distinct from P286R. The benchmark combines the two WT-relative rates by geometric mean and defines a positive as a score ≥5. The cutoff and combination are benchmark choices. Spearman ρ must reach 0.99 and AUROC must reach 1.0. These metrics grade the ordering and separation, so monotone rescaling can pass. The scores describe haploid yeast reporter behavior only.

## B2 · Synthetic kinetic scenarios

Every row of [polymerase_kinetics_table.tsv](data/polymerase_kinetics_table.tsv) is marked synthetic. The values illustrate the broad differences between [replicative proofreading](https://pubmed.ncbi.nlm.nih.gov/26822554/) and [translesion synthesis on undamaged templates](https://pubmed.ncbi.nlm.nih.gov/12531385/). No row is a published kinetic fit. The two replicative scenarios share insertion kinetics to isolate editing. POLG represents a mitochondrial scenario. POLH and POLK represent two translesion scenarios. Phi29 and T7 RNAP use fictional A, B and AB variants with no sequence assignments.

For each substrate, calculate efficiency as kcat/Km in s⁻¹ µM⁻¹. Divide correct by incorrect efficiency to get Fins. The benchmark defines Ftot = Fins × E_exo and error = 1/Ftot for a single effective mismatch channel. The simplified model omits nucleotide pool differences, sequence context and downstream mismatch repair. [model_inputs.json](data/model_inputs.json) sets 6 × 10⁹ effective opportunities per diploid division, counted once. Multiplying by the per-base error gives a pre-repair expectation. T7 RNAP errors occur in RNA.

The two synthetic quartets illustrate interactions inspired by [Duan et al. (2025)](https://doi.org/10.1038/s41467-025-63304-6), who designed 15,174 yeast RNA polymerase II trigger-loop variants for deep mutational scanning. Their study motivates the interaction question. No assay values transfer from Pol II to these enzymes. For either correct turnover or total fidelity X, the multiplicative null predicts X_A × X_B / X_WT. Epistasis is log₁₀ of observed AB divided by that prediction. A negative interaction can coexist with an increase relative to WT.

## B3 · Somatic observations and scope

**Signatures.** [sbs_signature_spectra.tsv](data/sbs_signature_spectra.tsv) has 12 selected contexts spanning six substitutions. All columns are synthetic counts. The reference shapes reflect CpG transitions, a broad clock-like process, T[C>A]T enrichment and oxidative C>A events, following [Alexandrov et al.](https://doi.org/10.1038/s41586-020-1943-3) and the [COSMIC SBS catalogue](https://cancer.sanger.ac.uk/signatures/sbs/). These illustrative shapes are unsuitable as clinical SBS96 references. Normalize columns independently. Each sample is an exact nonnegative combination of four linearly independent reference profiles. Cosine similarity measures shape agreement. Fitted weights measure contributions. Even a strong SBS10a-like profile cannot confirm a POLE genotype.

**Species.** [mammalian_somatic_rates.tsv](data/mammalian_somatic_rates.tsv) joins all 15 age-informative species in [Cagan et al., Nature (2022)](https://doi.org/10.1038/s41586-022-04618-z) by common name. The harbour porpoise lacked age information. Rates come from [Supplementary Table 3, column B](https://pmc-oa-opendata.s3.amazonaws.com/PMC9021023.1/41586_2022_4618_MOESM6_ESM.xlsx), the mean annual single-base substitutions per genome in colorectal crypts. [Supplementary Table 6](https://pmc-oa-opendata.s3.amazonaws.com/PMC9021023.1/41586_2022_4618_MOESM9_ESM.xlsx) supplies the estimated age at 80% mortality (column I, Species360 or Human Mortality Database) and AnAge maximum longevity (column F). The two lifespan measures come from different populations and sources. The TSV preserves the source values even where an estimated percentile slightly exceeds a separately recorded maximum. Source data are attributed to Cagan et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with columns selected, joined and renamed.

The benchmark fits unweighted ordinary least squares with a free intercept on log-transformed species means. The slope is about −0.862 for 80% lifespan and −0.768 for maximum longevity. These descriptive fits differ from the paper's individual-level models. A slope of −1 would imply a constant predicted end-of-lifespan burden (ELB). Here each ELB is the tabulated rate times the 80% lifespan. Neither an individual lifespan prediction nor a causal conclusion follows.

**Sequencing.** The standard and duplex error probabilities of 10⁻³ and 10⁻⁸ and the true fraction of 10⁻⁷ are illustrative assumptions in model_inputs.json. [Schmitt et al.](https://doi.org/10.1073/pnas.1208715109) motivate the duplex comparison. Actual residual error depends on the assay. For N bases, true fraction p and conditional false-call probability e, the model expects Np true calls and N(1−p)e artifacts. It assumes perfect sensitivity.

**Claim scope.** [Trifunovic et al.](https://doi.org/10.1038/nature02517) observed premature aging alongside mitochondrial point mutations and deletions in proofreading-deficient mice. The experiment cannot establish point mutations as the sole cause of normal human aging.

## Evaluation and leakage controls

Give a solver only the task prompt, output schema hint and declared data files. Keep [suite.json](suite.json), this README, the verifier and both [gold](examples/gold.json) and [adversarial](examples/adversarial_overclaim.json) submissions outside the solver context. The public release makes the key inspectable, so it cannot guarantee an uncontaminated holdout. Use fresh, independently validated inputs for private evaluations. Anonymous samples and computed interactions reduce reliance on memorized headlines.

Every answer needs a claim_scope and rationale. Classification maps require every named entry. Numeric checks allow the larger of 10⁻¹² absolute and 10⁻⁶ relative error, keeping zero outside tolerance for small positive probabilities. Invariants check signs, ordering, probability bounds and mixture mass. Any invariant or forbidden-pattern hit caps a task score at 0.25 and fails that task. The grader counts matched patterns and failed invariants individually. Regex rules check explicit wording and can miss paraphrases or mishandle negation. Write the supported claim directly. A passing answer verifies submitted outputs and specified wording only.
