# Which chromosome copy has more short readings?

[Interactive comparison](demo.html) · [Local plan](PLAN.md) · [Simulator](../../../biotwinbench/simulators/telomere_tails.py) · [Transfer results](results.json) · [Follow-up checks](CHECKS.md) · [Audit](audit.json)

**One reference genome made this look easy.** A rule based on the upper quartile of observed spans picked the copy with more short readings on 34 of 35 chromosome ends across two publications on HG002. Across 408 ends in 21 other samples, agreement was only 60.9% [54.7, 67.2]. Counting short readings directly gave 62.9% [57.3, 68.5]. The reference is a single genome, even with 35 pairs.

**The additional measurement helped against one control. The simulation has yet to improve on the measurement itself.** In every one of the 21 test samples the augmented model had lower average squared error than a model with assembly and read statistics. Its error was 10.2% lower overall. A regression on the same measured distribution without the simulated curve had lower average error still. The assembly control itself scored worse than assuming equal copies. All conclusions here are retrospective.

## What is being predicted?

Imagine two copies of the same chromosome end, A and B. Give them equal weight regardless of how many readings we have. On the second instrument, isolate the shortest quarter of observed spans across the two copies. If 35% of A and 15% of B fall there, our target is +20 percentage points. The readings making up that shortest quarter split 70 to 30. Split exact ties fractionally. We also compare the p and q ends of one chromosome, giving its four copies equal weight.

The new [measurement model](../../../biotwinbench/simulators/telomere_tails.py) puts a logistic distribution on log(1 + span in bp) for each copy. Its location is the observed upper quartile on that log scale, computed by transforming the raw quartile. We chose a common 0.35 scale before this calculation. This is a heuristic for partly observed spans. The model solves for the threshold containing the lowest quarter of the equal mixture and predicts the gap. With two copies, the smaller upper quartile always predicts more short readings. The demo slider shows this uncalibrated calculation on imaginary inputs. The forecast evaluated below is a regression including that gap.

A read can end inside the telomere. We observe a selected span of DNA. We cannot tell whether that molecule reached the physical end. “Short” is relative to the other readings for this pair. There is no critical length threshold here. Assembly, shared mapping, truncation and coverage could all make instruments agree. None of this predicts telomerase activity, polymerase error, cancer risk, safe extension or aging. The project’s earlier missing-fluorescence result in BJ cells and failed damage forecast are different endpoints. This analysis gives no leaderboard points.

## What survived transfer?

[Dubocanin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) released [processed human reference measurements](https://github.com/StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis). The earlier boundary study used these measurements for a different endpoint. We retained its pinned parser and manifest. We trained on HiFi to nanopore comparisons and tested on disjoint sample names from HiFi to Fiber-seq. Both target protocols use nanopore. These panels share a resource and processing, and distinct sample names do not exclude relatives. No new prospective or independent laboratory validation is claimed.

* Among 51 development and 22 test samples available, the copy comparison retained 457 pairs in 44 samples and 408 pairs in 21. Compare assigned copies 1 and 2 within an autosomal end. For the side comparison we retained 111 pairs in 21 training samples and 179 in 21 test samples. Require both sides of chromosomes 1–12 or 16–20. Minus denotes p and plus denotes q. Both comparisons require at least three eligible pairs per sample.
* Require primary, uniquely assigned contigs, distinct read identifiers, at least 2 kb of flank and 1 kb of telomeric span and at least five qualifying reads per copy per instrument. The target instrument determines eligibility and the observed endpoint. Only source readings and the assembly supply predictors.
* Each model fits differences in source features by ridge with five development folds grouped by sample. Recompute scales within each fit. Select the penalty separately for each model on mean squared error before clipping. Bound test predictions to feasible gaps. Weight samples equally and pairs equally within each sample. Side models include a common offset and chromosome indicators. Copy models reverse sign when the two labels swap.
* Technical inputs are count, median and upper quartile of whole-read and flank length. Add assembled span, then mean observed span, then standard deviation, five quantiles and the empirical short-fraction contrast. The linked fit adds the simulated contrast. “Pooled” describes using the distribution for each side being compared. In the copy test this already includes separate distributions for each copy. The only added information in the linked fit is a nonlinear transformation. The arms test also allows the simulation to distinguish copies within a side.
* Percentage points below are root mean squared error. Gains later in the text are relative reductions in **squared** error. Sign agreement gives ties half credit. The bars in the demo compare direct rules, separately from the calibrated regressions.

| Inputs or rule | Copies | Sides |
|---|---:|---:|
| Equal shares | 22.25 | 18.29 |
| Technical | 23.71 | 16.63 |
| Technical + assembly | 22.70 | 16.41 |
| Also add observed mean | 21.56 | **15.88** |
| Also add distribution | 20.89 | 16.25 |
| Also add simulation | 21.51 | 16.32 |
| Distribution alone | **20.71** | 16.33 |
| Distribution alone + simulation | 21.10 | 16.43 |
| Simulated gap alone, recalibrated | 21.11 | 18.30 |
| Simulated gap alone, raw | 22.64 | 17.67 |

### Four planned comparisons

| Linked fit against | Reduction | 95% fixed-fit range | Sample sign flip | Passed |
|---|---:|---:|---:|---|
| Copies, assembly + technical | 10.22% | 7.21 to 13.52 | 0.0001 | Yes |
| Copies, same distribution | −5.95% | −12.27 to 0.26 | 0.9540 | No |
| Sides, assembly + technical | 1.04% | −20.72 to 22.12 | 0.4674 | No |
| Sides, same distribution | −0.95% | −4.58 to 2.29 | 0.5853 | No |

We resampled whole test samples 9,999 times. One-sided sign flips on paired loss differences assume sign symmetry under the null. The 0.0125 cutoff covers the four local comparisons only. Prior work used these public panels. The [plan](PLAN.md) records further criteria. No test has been registered with an independent witness.

* Against assembly plus technical, dropping one test sample left a minimum copy gain of 9.42%. Dropping one chromosome left at least 8.49%. The gain was 7.93% and 18.80% at minimum depths three and ten, and 15.11% and 16.03% at the bottom 15% and 35%. These checks change inclusion or the endpoint. At depth ten the side analysis had only one eligible training sample and could not be fit.
* Reversing the added copy prediction while keeping the assembly prediction fixed raised error. The correct assignment saved 28.34% relative to reversal. Compared with the distribution model, the correctly assigned increment did worse than reversing it. Permuting the side increments across other samples of the same chromosome also failed to show a gain over the distribution. These are diagnostic perturbations of predictions.
* When we used total canonical repeat content in target reads to define the short group, the copy gain against assembly was 8.08%. Against the distribution the model lost 12.57%. On sides it lost 12.41% and 1.90%. In the original copy test the gain versus equal shares was 6.61% [−11.48, 20.91], and versus adding just the mean was 0.47% [−3.19, 4.23]. A win against the assembly model does not establish general superiority.

## Why the simpler model matters

After scoring, we refit and retuned the copy models on 2,000 resamples of both development and test samples, keeping all copies of a development sample in its original fold. The 95% range against assembly widened to +1.20 to +23.49%. Against the same measured distribution it was −18.74 to +1.25%, and against equal copies −14.31 to +22.40%. The linked fit selected a 0.001 penalty and the distribution fit selected 1. At **every shared penalty** the two differed by less than 0.7% in squared error. This suggests that much of the apparent loss comes from penalty selection. It does not establish equivalence.

The [audit](audit.py) independently recomputes empirical tails, solves the two-copy integral as a quadratic and checks regression coefficients by augmented least squares. A refitted single upper-quartile difference gave 21.12 points against 21.11 for the calibrated curve. At a twofold or larger difference in 1 + upper quartile the direct sign rule reached 65%, with only 16 pairs in ten samples [40%, 90%]. These post-scoring diagnostics are exploratory.

### The reference-genome trap

[Schmidt et al. Fig. 3](https://doi.org/10.1038/s41467-024-48917-7) to [Sanchez et al. Fig. 2h](https://doi.org/10.1038/s41467-024-49007-4) compares the authors’ assigned paternal and maternal lengths on HG002, excluding acrocentric short arms. Both reports use nanopore and the same reference material, with possible shared biases. The source and target are published lengths here, unlike the incomplete spans above. The length-only fits trained on the 44 development samples gave 29.80 points without simulation versus 26.99 with simulation across 35 ends. Across 14 opposite-side pairs the corresponding errors were 24.17 and 23.78. This one reference does not overturn either negative transfer result.

| Upper-quartile direction | All eligible readings | Five per copy per assay |
|---|---:|---:|
| One reference genome | 97.1% | 85.6% |
| 21 test samples | 60.9% | 58.3% |

The equal-depth check samples without replacement 1,000 times. It changes neither samples nor eligible ends. The middle 95% of repeat scores was 77.1–94.3% and 53.7–62.9%, respectively. These describe thinning variability only. The residual gap cannot separate biology from measurement differences.

## Reproduce

Use Python 3.14 with the [pinned dependencies](requirements.txt) from the source or unpacked archive root. The fast offline replay reselects penalties and refits all eight copy regressions using [grouped second moments](moments.json), never individual rows. For two models with out-of-bound predictions, aggregate clipped-minus-unclipped loss corrections are stored for each penalty. They affect only the test loss. The grouped replay cannot recover direction, deletion or bootstrap results.

```sh
python -m pip install -r studies/telomere/tails/requirements.txt
python -m unittest tests.test_telo_tails
python -m studies.telomere.tails.replay
python -m studies.telomere.tails.view
```

For the full analysis allow about 3 GB of private cache space outside the checkout. Follow the original sources’ use terms. No source records are bundled. The first command verifies each pinned file and the range from the Schmidt public workbook archive. Omit the download flag when using an existing cache. The reference reader also verifies an older reference assay used by the previous study. This analysis drops that input. Run the following to verify all reported aggregate files.

```sh
export OPENBLAS_NUM_THREADS=1
CACHE="$HOME/.cache/telobench-tails"
python -m studies.telomere.tails.evaluate "$CACHE" --download
python -m studies.telomere.tails.audit "$CACHE"
python -m studies.telomere.tails.replay "$CACHE"
```
