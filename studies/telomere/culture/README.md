# Does the signal travel?

[Try the offline comparison](demo.html) · [Study contrasts](gap.json) · [Local comparisons](units.json) · [Initial test](results.json)

We tested whether the strength of the link between a B-cell mutation pattern (SBS9) and telomeric DNA could travel between studies. Each destination could use its own training cases to calibrate the measurement scale. **The link helped across two chronic lymphocytic leukemia (CLL) cohorts. It had no reliable advantage in German lymphoma or cultured B cells.** Learning the link directly in each leukemia cohort worked about as well as importing it.

These retrospective studies include 460 UK CLL samples, 90 Spanish CLL samples, 100 primary German B-cell non-Hodgkin lymphomas and 116 human lymphoblastoid cell lines. They test same-sample prediction. The model estimates no enzyme activity, DNA copying accuracy, future telomere loss or cancer risk. It makes no intervention or safety claim. Official scores stay frozen.

## What crossed between studies

The source sends one number, the correlation of SBS9 with the outcome after adjusting both measurements for the same background features. It was 0.493 in UK CLL, 0.625 in Spanish CLL and 0.096 in cultured cells. Each destination uses four training folds to estimate its background and residual scales. If its residual outcome and SBS9 standard deviations are s and t, a source correlation r gives weight r × s/t. For a held-out specimen we add that weight times its deviation from expected SBS9 to the background prediction. No held-out outcome enters that prediction. A fully local comparison estimates r from the destination training folds too. This is equivalent to fitting linear regression with SBS9 there.

The table reports **percent reduction in held-out mean squared error** relative to refitting the background without SBS9. Intervals are paired 95% bootstrap percentiles from [the four-study calculation](gap.json). The two directions are dependent. A negative value means larger errors. All outcomes are on log scales.

| Learned in | Other CLL cohort | German lymphoma | Cultured B cells |
|---|---:|---:|---:|
| UK | +33.6% [9.8, 52.1] | +3.3% [−26.6, 24.2] | −18.5% [−52.2, 6.0] |
| Spain | +22.9% [8.1, 33.3] | −3.1% [−44.9, 22.7] | −31.3% [−80.3, 0.7] |

* **Direct contrasts.** Each bootstrap draw uses the same source estimate for every destination. The differences between the CLL gain and the cell-line gain were 52.1 and 54.3 percentage points. Bonferroni-adjusted intervals for the four planned follow-up contrasts were [12.3, 103.7] and [14.8, 120.4] for cell lines and [−5.7, 77.9] and [−10.8, 91.0] for Germany. Only the first two exclude zero. The units are differences of relative gains, which can exceed 100 points when one model increases error.
* **Local fitting.** Adding SBS9 locally cut squared error by 23.9% in the UK and 34.0% in Spain. Importing the link instead raised error by 1.2% and 0.7% relative to those local fits. Both paired ranges include zero. Imported models reduced mean absolute error against the background alone by 10.5% and 18.0%.
* **Stronger comparisons.** Against quadratic ridge controls the UK-to-Spain gain was 40.9% and the reverse gain was 24.3%. These are point checks. Replacing measurements by their training percentiles gave gains of 37.1% and 18.4%. In 20 other fold assignments, linear gains were 31.3–40.1% and 20.9–23.5%. Predicting matched comparison DNA instead gave −0.8% and −0.6%. In the lines, a control targeting whole-read length gave gains within 0.4 points of zero. The control refits the source link on the alternative outcome too.
* **What the gap cannot tell us.** The cell lines differ in culture history, sequencing, variant selection, signature fitting and the endpoint itself. The cancer outcome is telomeric DNA content, while the cultured-cell outcome is the part of a molecule captured beyond a telomere boundary. Even the CLL cohorts have different controls. Spanish and German samples share PCAWG processing. Restricting the cancer backgrounds to the three common controls increased the two CLL gains to 44.8% and 39.2% and made both German comparisons negative. These observations cannot disentangle disease from study design.

## The original test failed

We matched **119** public reference line keys between two publications. Each roster entry has B-lymphocyte source metadata. The sampled trios have 357 distinct member keys. Three telomere files decompressed to no reads. The other 116 passed the eligibility criteria. Prior work had examined the telomere resource and the three tumor cohorts. The cross-publication cell-line comparison was new to this analysis. No one outside the project supervised the split.

1. [Primary plan](PLAN.md) and [results](results.json). We estimated SBS9 fractions from published autosomal mutation contexts by a four-profile nonnegative least-squares approximation. We did not reproduce the original authors' site-filtering adjustment. A separate check excluding 183 of 55,812 calls with inconsistent allele and context labels gave similar results. The counts here cover all 119 matched lines. No call lists or individual-level data are bundled.
2. A read had to cross the boundary, have consistent coordinates and a unique name. We took the median span at each contig and boundary with at least five observations, then the log of the median across those ends. Each line needed 200 reads and 20 ends. A molecule can stop inside the telomere. This records a selected span. It does not establish its full physical length or its change with age.
3. A locally fitted linear ridge model with SBS9 **increased** error 1.0% (gain interval −7.2 to +9.2%). The quadratic gain of 5.7% [−13.1, 34.6%] was smaller than its 7.7% gain on the technical whole-read-length control. Only 4 and 8 of 20 additional partitions improved, respectively. Neither model beat the training mean on squared error. The linear count-stratified permutation tail fraction was 0.43. Three other fractions were also checked. No positive primary claim passed.
4. [Optimistic limit](LIMIT.md) and [calculations](limit.json). Random halves of the mutation counts and reads had median between-line correlations of 0.867 and 0.976 respectively over 100 splits. This is repeatability within these sources, with no protection against shared bias. In these 116 lines, even fitting one linear background to every answer could only tie or beat the held-out baseline with an SBS9 coefficient between −0.923 and +1.356. We derived that range by residualizing both the outcome and the fraction, then solving a quadratic in the coefficient. Its upper endpoint varied from 0.91 to 2.56 in paired resampling. Assembly-based lengths, which share measurement information, gave an upper endpoint of 1.355.
5. [Fixed weights](STRESS.md) and [stress tests](stress.json). Applying the two earlier leukemia coefficients, 1.820 and 2.177, directly to the log read span increased squared error by 58.5% and 84.0% against retuned controls. Errors rose with both weights after every single omission and in all 20 further partitions. Restricting to 104 lines with recorded distinct families, using only reads 12–20 kb long, and scoring assembly lengths separately retained the loss. The six adjusted lower endpoints on excess squared error were positive for both weights and all three readouts. This tests a literal conversion across unlike scales. A smaller weight of 0.2 chosen after seeing these data cut error 1.6% with a range spanning zero.
6. [Scale adjustment](UNITS.md) and [direct gaps](GAP.md) were designed **after** those failures. Results remain exploratory. Source and destination exposures have different estimation errors. The reports do not claim a newly discovered SBS9 association. [Machado et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9402440/) previously studied related variation in B cells.

## Methods and replay

The UK background includes log comparison content, transformed structural, substitution, indel and copy counts, quality metrics and selected IGHV status, which can itself use SBS9. Spain includes log comparison content, structural and substitution burden, age, sex, stage, purity and ploidy. Germany uses comparison content and the two burdens. The cell-line background includes reported sex, autosomal substitution burden, read count, eligible end count and two whole-read-length summaries. See [the transfer implementation](units.py) and [observation model](../../../biotwinbench/simulators/telomere_culture.py).

All scoring folds hold out people or cell lines. In the exploratory transfer contrasts, 1,000 draws independently resample participants inside each study and refit both source and destination with repeated observations in the same fold. The three-study report uses a separate draw sequence from the four-study report and has slightly different percentile endpoints. The original cell-line test used 500 draws. The resampling treats study records as independent. It cannot cover selection, unknown relationships, an entirely new laboratory or all analyses tried. Each local plan has a checksum, without external registration.

Open [demo.html](demo.html) directly. No server or network is required. With Python 3.14 on Linux, run from the project or extracted kit root. The first check uses bundled aggregates only. The final command downloads about 380 MB of public research files into a private folder outside the checkout. Keep those inputs private. Omit the download flag when reusing the cache.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/culture/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_culture
python -m studies.telomere.culture.replay
python -m studies.telomere.culture.replay "$HOME/.cache/telobench-culture" --download
```

The full run takes several minutes after downloading. It checks [input hashes](inputs.py), verifies tumor joins against named columns, rebuilds all five reports and compares with numerical tolerances. A [separate solver](direct.py) checks 36 point estimates by subtracting the transferred term before fitting each background with a pseudoinverse. This checks the arithmetic and shares the input preparation. It does not recompute the intervals independently. The kit contains code and aggregate results only. Study and database terms apply separately from the code license.

## Attribution

- [Caballero and Koren](https://pmc.ncbi.nlm.nih.gov/articles/PMC10300552/) supplied Table S1 and Data S1. Reference profiles for SBS1, SBS5, SBS9 and SBS40 come from [COSMIC v3.2 via SigProfilerAssignment](https://github.com/AlexandrovLab/SigProfilerAssignment/blob/236e52b3c68a36fdce9edaca4b3ab4ac626f625b/SigProfilerAssignment/data/Reference_Signatures/GRCh38/COSMIC_v3.2_SBS_GRCh38.txt).
- [Dubocanin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) provided [processed reference telomere data](https://github.com/StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis). We acknowledge the Human Pangenome Reference Consortium (BioProject PRJNA730823) and its funder, the National Human Genome Research Institute. See [HPRC data-use expectations](https://humanpangenome.org/data-use/).
- [Robbe et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9649442/) supplied UK CLL summaries. [Sieverling et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7002710/) and [UCSC Xena PCAWG](https://pcawg.xenahubs.net/) supplied Spanish CLL and German lymphoma summaries. No survival variable enters a model.
