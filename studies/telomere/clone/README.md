# Can a B-cell mutation pattern help estimate telomere content?

[Explore the results offline](demo.html) · [Main comparison](signature.json) · [Transport and uncertainty](audit.json) · [All 48 patterns](specificity.json) · [Failed first hypothesis](results.json)

Adding an SBS9 measurement reduced held-out mean squared error on log tumor telomere content by **22.7% in UK chronic lymphocytic leukemia (CLL) and 33.8% in Spanish CLL**. We learned its weight in the opposite country and refitted the other coefficients locally. The result held under stricter controls. It does not establish that an imported coefficient beats local learning. Freezing the whole model increased UK error.

This is an exploratory check on previously published data. The analysis connects mutation-pattern estimates to telomeric DNA in the same samples. It does not show that a mutation process lengthens telomeres, measure telomerase or proofreading activity, or predict future aging or cancer risk. No model ranking changed.

## What traveled

Each row compares an independently tuned regression with a version adding the fraction of substitutions attributed to SBS9. This signature is associated with B-cell history. Other processes, subtype, sample composition and shared measurement errors could all explain the relationship. Both measurements come from sequencing. [Machado et al.](https://www.nature.com/articles/s41586-022-05072-7) already reported an association in memory B cells and [Robbe et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9649442/) describe related patterns in CLL. The research question here concerns **out-of-sample error, transfer and failure**, without a priority claim.

| Receiving cohort | Weight learned elsewhere | Error reduction | Fitted locally | Imported versus local |
|---|---:|---:|---:|---:|
| UK, 460 | 2.177 | 22.68% [10.44, 34.33] | 22.68% [14.30, 32.56] | +0.01% [−10.37, 6.27] |
| Spain, 90 | 1.820 | 33.76% [16.64, 49.52] | 36.91% [11.77, 56.35] | −4.99% [−34.25, 18.28] |

The displayed ranges are central 95% percentiles from a later check with 500 joint resamples. Each draw independently resamples people within each country, keeps duplicates in the same original folds and redoes training, tuning and both transfers. These ranges describe sampling variability conditional on these studies, analysis choices and partitions. They do not cover study selection, new sites or the many exploratory tests. The two directions use the same two datasets. They are dependent.

In each training split we fit a ridge regression to log content minus the imported weight times the SBS9 fraction. We restore that term on held-out records. The reference fits log content directly. Both receive log comparison content, log(1 + substitutions) and log(1 + structural count). The UK adds log(1 + indels), log(1 + copy-number alterations), six sequencing metrics and IGHV mutation status. Spain adds age, sex, stage, purity and ploidy. Covariate availability differs. Neither cohort received the other cohort's complete set of controls.

Five outer folds hold out whole people. Training-only scaling and five inner folds select the penalty separately for each fit. The source slope uses the entire source cohort with internal tuning. Error reduction is 100 × (1 − augmented MSE / reference MSE). These percentages describe error on the log scale, never the proportion of aging explained. The original check with 10,000 resamples of fixed paired predictions gave 12.11–32.07% in the UK and 20.02–45.81% in Spain. Across 20 more fold assignments point gains spanned 21.79–25.00% and 23.58–39.03%. In neither country did any of 999 shuffles of the held-out fractions do as well. Shuffles preserve folds and, where available, IGHV group. They can disturb other associations.

## Where the explanation weakens

| Change to the test | UK | Spain |
|---|---:|---:|
| Add squares and interactions to the controls | +16.59% | +15.70% |
| Keep only the lowest 95% of fractions in each cohort | +25.98% | +31.38% |
| Give the control an SBS9 presence flag | +12.17% | +8.16% |
| Keep only positive fractions in the receiving cohort | +22.59% | +2.24% |
| Predict matched comparison content instead | −0.49% | −0.53% |

* In Spain only 39 cases had positive SBS9 estimates. Among those the fixed-prediction range was −22.58 to +26.35%. Even the presence-adjusted comparison across all Spanish cases includes zero. The data give limited evidence for a graded relationship in Spain. The negative control fits separate weights and omits comparison content from the predictors.
* In the UK, dropping IGHV raises the gain to 34.56%. Status assignment can itself use SBS9. Restricting to 246 with Sanger annotations gave 32.52%. A later test on the 245 numeric readings replaced the published status with measured IGHV percentage, its square and a cutoff indicator. The gain was 23.66% [7.73, 36.39]. A separate length estimate on the same sequencing data gave 25.82% [17.06, 33.71].
* A first implementation mistakenly included a UK length estimate in place of the indel count. We discarded that run. The corrected version reads the counts by sample key. A second reader using named headers independently reconstructs and verifies all CLL model matrices. The initial mistake and prior access to these cohorts rule out a blind evaluation claim.

## Freeze the whole predictor

These later tests fit both regressions on only the source country, using the three common controls above. No target measurements are used to estimate coefficients. Structural counts are breakpoints in PCAWG and structural variant counts in the UK. The two German comparisons use the same 100 primary B-cell lymphoma samples, from a different project in the same PCAWG resource as Spain.

| Source → target | Change in MSE, positive is better | Change in error variance |
|---|---:|---:|
| Spain → UK | −11.15% [−28.06, 3.29] | +43.36% |
| UK → Spain | +34.48% [19.32, 48.66] | +43.34% |
| Spain → Germany | −2.43% [−22.03, 11.57] | +20.48% |
| UK → Germany | +26.41% [15.30, 36.29] | +18.16% |

The last column ignores systematic offsets. It helps diagnose calibration failure. For example, the Spanish model's average log error in the UK went from +0.07 to −0.36 after adding SBS9. A good relative ranking cannot fix a bad absolute estimate. With local refits on the common controls, the two imported slopes improved German MSE by 9.77% and 10.99%, both with intervals crossing zero.

## Could any of 48 patterns do this?

Using the common controls and learning each signature locally, SBS9 ranked first by MSE reduction in both Spain (47.18%) and Germany (9.50%). With the entire Spanish model frozen, **41 other patterns did better in Germany**. With SBS1 and SBS5 also included as controls, the local SBS9 gain was 20.65% [4.71, 32.70] in Spain and 1.78% [−10.69, 11.96] in Germany. Adding SBS9 to all 47 others changes regularization because the fractions sum to one. It cannot supply new information. Many signatures are absent or rare. The rank is descriptive and the 48 competitors are dependent. This comparison uses fewer controls than the main CLL test and came after seeing its results.

## The original idea failed

[First plan](PLAN.md) · [SBS9 extension](SIGNATURE.md) · [Additional checks](AUDIT.md) · [Pattern comparison](SPECIFICITY.md)

We first tested whether more substitutions in a group of blood cells implied shorter telomeres relative to other groups from the same sample. The fitted log slope of −0.650 in transplant samples **increased** immune-cell contrast MSE by 125% against equal lengths and 26.17% against refitted technical and cell-group controls. Excluding memory B still increased error by 9.33% against the latter controls. The reverse slope reached its constraint of zero. A secondary CML analysis with only four people improved on the label model by 79.87% but had large uncertainty versus a freely fitted slope. It cannot rescue the first hypothesis.

Among 74 memory B colonies from six people the SBS9 fraction improved log length prediction by 6.82% [−8.55, 39.98]. The gain was 22.87% excluding tonsil, 1.63% excluding estimates over 15 kb and −6.13% against quadratic controls. A within-person comparison gained 28.66% in five people but required their outcome averages. Evidence outside blood cancers remains weak.

The plans are local records of decisions in sequence. Their hashes guard against accidental edits and provide no independent timestamp. We knew published findings and had used some of the sources in earlier analyses. The slider refits nuisance coefficients at each weight while keeping each fold's original baseline penalty fixed. Linear regression makes the resulting change in squared error quadratic in the weight. The main tests retune penalties. Slider choices use visible answers.

## Inputs and replay

* [Uryu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12283406/), Fig. 5c–d. The reader checks plot geometry, labels and 686 markers per panel series. It uses group distributions and never guesses which dots belong together across plots. Eight panels represent seven people.
* [Machado et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9402440/), Supplementary Table 3 and [their analysis repository](https://github.com/machadoheather/lymphocyte_somatic_mutation). The initial comparison uses 681 colonies. [Kamizela et al.](https://doi.org/10.1038/s41586-025-08817-2) and the [CML tables](https://github.com/nangalialab/CML) provide the 241-colony challenge.
* [Robbe et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9649442/), Extended Data Fig. 8a and Tables S2, S3 and S26. We use 460 of 485 samples with recorded structural counts. We use the supplied SBS9 value as a fractional exposure. [Sieverling et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7002710/), Supplementary Table 1 and [UCSC Xena PCAWG](https://pcawg.xenahubs.net/) supply the Spanish and German inputs. We divide Signature_9 by the total exposure. Across sources, signature calling and control tissues may differ. Sequencing-derived telomeric content is a proxy for abundance of telomeric DNA.
* Public research inputs remain subject to source terms. No participant rows, sample identifiers or raw supplements are in the package. Use a private directory outside the repository and keep it private. Source URLs and SHA-256 pins are in [sources.py](sources.py) and the [shared reader](../rearrangement/sources.py). The latter includes legacy clinical matching checks. No survival fields go into these fits.

Open [demo.html](demo.html) directly, without a server. From the root of the extracted package on Linux with Python 3.14, run the commands below. The first replay checks the archives and display. The final command independently downloads all 14 public inputs, checks their hashes and recomputes the four reports. Omit the download option on subsequent runs. The full check allows small numerical differences across platforms.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/clone/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_clone
python -m studies.telomere.clone.replay
python -m studies.telomere.clone.replay "$HOME/.cache/telobench-clone" --download
```

A decisive next test would lock the SBS9 weight, assay definitions and calibration rule before receiving a new cohort, then score change between visits after controlling for baseline telomere content, subtype and treatment history. That would address timing, which all the cross-sectional comparisons leave unresolved.
