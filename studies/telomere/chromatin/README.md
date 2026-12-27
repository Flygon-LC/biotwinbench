# What did the model learn at the telomere boundary?

[Interactive results](demo.html) · [Initial plan](PLAN.md) · [Initial numbers](results.json) · [Distance test](DISTANCE.md) · [Site selection](POWER.md)

**The original hypothesis failed.** Given the local DNA letter counts, the fraction of interrupted repeats contributed no clear additional predictive value. In an exploratory follow-up, counting adjacent letters helped predict the difference in labelling between the two copies of a chromosome end. That advantage disappeared when we scored only the interiors of uninterrupted repeats. Two controls suggest that simply measuring fewer sites cannot explain the change.

This study is part of TeloBench's unranked research track. It tests a measurement model, with no inference about a person's health. The [Dubocanin et al. preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) already describes differences in accessibility between repeat types on individual molecules, with position and genome background checks. Here we ask how well one instrument can predict another on separate molecules. We used the [authors' public data and maps](https://github.com/StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis). The data overlap our earlier work on read spans.

## The diagnostic

Picture two copies of one chromosome. A DNA sequence measurement from PacBio HiFi gives the difference in how often letters occur next to each other on those copies. A separate Oxford Nanopore Fiber-seq measurement gives the difference in the fraction of sites marked by an enzyme. Can we predict the second difference from the first? Errors are squared differences in label rates. A gain of 10% means 10% less mean squared error than forecasting equal rates for the two copies. It says nothing about percent accuracy or years of ageing.

We fit in the first kilobase (kb) and tested at three distances. For each prediction we excluded the entire sample and chromosome from training, including selection of the regression penalty. We gave no weight to results from the later two kb when fitting. Each region used the same 21 human reference samples. The regions overlap in samples and molecules, so these are not independent replications.

| Sites scored on matched molecules | 0–1 kb | 1–2 kb | 2–3 kb |
|---|---:|---:|---:|
| Paired ends / windows | 362 / 1,307 | 351 / 1,324 | 323 / 1,267 |
| All sites | 12.3% [8.3, 16.8] | 9.5% [5.4, 13.9] | 4.7% [−0.2, 10.4] |
| Same count, randomly chosen | 10.7% [7.1, 14.6] | 8.9% [5.1, 12.8] | 4.5% [−0.2, 10.0] |
| Same count and clustering, random position | 10.3% [6.9, 14.0] | 8.5% [4.9, 12.3] | 4.4% [−0.2, 9.7] |
| Actual repeat interiors | −8.2% [−15.8, −1.5] | −9.1% [−16.7, −3.7] | −4.6% [−9.0, −0.6] |
| Interior sites after separate training | 0.2% [−1.6, 1.6] | 0.7% [−0.2, 1.7] | −0.7% [−2.1, 0.6] |

The first four scored rows use the **same forecasts**. Transferring a model to a narrower target without refitting can itself hurt. The last row tests this directly. After refitting to interior labels, the apparent disadvantage disappeared, with no clear benefit over equal copies.

Against a refitted letter-count model, adjacent pairs saved 6.9% [3.4, 10.0] near the boundary, 2.1% [−0.8, 4.7] in the second kb and 0.1% [−2.3, 2.7] in the third. Against using the adjacent pairs in a displaced window, gains were 7.1% [4.4, 10.1], 2.2% [−1.7, 5.8] and −1.1% [−3.4, 0.9]. The evidence for local order beyond base composition is strongest near the boundary.

**Paired check.** The endpoints have different variances. We compared the amount of squared error saved in common units as well. Subtracting the saving on interior sites from that on all sites gave 2.19 [1.66, 2.80], 1.75 [1.16, 2.44] and 0.85 [0.56, 1.17] in squared percentage points. That difference was positive in 21, 20 and 21 of 21 samples respectively. The all-site prediction beat equal copies in 18, 16 and 15 samples. These are different questions.

For the random controls we retained exactly the number of interior sites in each molecule and window. Uniform selection without replacement adds the exact finite-population variance to the squared error. The additional clustering check, introduced after seeing the uniform control, averages over every circular rotation of the interior mask in eligible-site order. It preserves gaps in site counts, not physical base distances. Both controls keep the expected label rate unchanged, so the expected absolute error saving over zero is unchanged by construction. Their percentage gains account for added noise. The random rows are sensitivity analyses, not additional observations. [Full aggregate results](power.json)

## What failed before this follow-up

1. **Interruptions.** With the sample and chromosome excluded, including local interruption burden with technical variables, local letter counts and whole-kb interruption burden saved 7.5% [3.9, 11.6] versus equal rates. Against technical variables and local letter counts alone the result was −0.5% [−1.1, 0.2]. Adding local burden to the model already given global burden saved 0.1% [−0.5, 0.6]. Reversing or shifting the local windows made little difference. The interior-only label rate showed no clear prediction, even against zero. The pooled interior slope went in the opposite direction to the hypothesis. The initial plan also failed at the eight-read threshold.
2. **Order.** The [distance extension](distance.json) first tested a fixed list of eleven six-letter patterns from the study's genome background tables. Compared with single letters, they saved 6.7%, 3.2% and −0.5% in successive regions for the full label rate. Against adjacent pairs those differences were −1.3%, −1.7% and 0.2%. Adding the patterns to adjacent pairs did not consistently help. These results use all windows with adequate labelling data before matching on repeat interiors. This led to the retrospective comparison above. None of the extensions was registered independently.
3. **Different platform.** The external reference cell line HG002 has published PacBio Fiber-seq patch calls. It lacks the equivalent site endpoint in these tables. We transferred the first-kb patch models without tuning. At the default boundary, the single local interruption slope was nearly zero and gave essentially zero benefit over equality. Using the eleven patterns and letter frequencies gave −8.5% [−21.1, 3.4] across 21 paired ends and −4.5% [−27.2, 4.5] across ten ends in the next kb. No end met the coverage rule in the third kb. A single line from the same publication is a weak external check.

## Reproduction details

* Use the 22 available human pangenome file pairs. One HiFi file contains no rows. Keep uniquely assigned autosomal ends and exclude duplicate molecule IDs within and across the paired assays for a sample. Require 2 kb of flank and coverage of the entire region. Fiber-seq reads must have at least 15 kb, 100 modification calls and ten reported protected spans. Infer the callable strand and positional offset from agreement of calls with A or T across the read, requiring 99% agreement. Measure each 250-base window on the telomere side from the mapped boundary. The patch endpoint counts the union of covered bases.
* Require five distinct reads per copy per assay and at least three eligible ends per sample. Average per-molecule rates using at least ten callable sites per molecule and at least three usable reads per copy per window. Interiors omit six bases at either end of runs of at least three intact repeats. In the diagnostic, impose the interior requirement on every comparison. Site selection uses the target sequences, so these results are conditional on measured coverage. Sequencing errors, mapping, shared reference choices and strand imbalance can affect both selection and scores.
* Take copy 1 minus copy 2. Within each sample weight ends equally and windows equally within ends. Weight samples equally. Fit ridge regression without an intercept, normalizing by training root mean square. Select a penalty from 0.0001, 0.01, 0.1, 1, 10 and 100 by four inner folds of training samples. Controls refit their own coefficients and penalties. Technical variables are log-transformed depth, median molecule length, flank, span and assembly span. The primary model uses local A, C and T frequencies, the mean of four median interruption fractions and the local median. Oracle diagnostics add target composition and strand. The adjacent-pair model uses letter fractions and all 16 adjacent-pair frequencies. Pattern counts use non-overlapping matches within each window for each dictionary entry. The displacement check cycles the order features by one window while keeping local letter counts.
* Intervals are paired 95% percentile ranges over 10,000 resamples of samples, conditional on fixed predictions. They omit training uncertainty, correlations between relatives, and model selection across analyses. There is no multiplicity adjustment. For HG002, resample chromosome clusters and apply equal weights per end. Register the BED12 patches against the [HG002 v1.1 reference](https://human-pangenomics.s3.us-west-2.amazonaws.com/T2T/HG002/assemblies/hg002v1.1.fasta.gz.fai) using the terminal tract maximizing intact bases minus 0.5 times span, also checking 0.4. Reference coverage is limited to the BED rows, whose boundaries need not represent complete reads.

## Replay

From the repository root in a clean Python 3.14 environment with NumPy 2.5.4, run the following commands. Allow about 1 GB of private cache space. The first download uses public [study tables](https://s3.kopah.uw.edu/dubocd/index.html) and short reference assembly ranges. The replay verifies 50 input digests, 88 terminal slices, the three plan digests, every aggregate result and the offline exhibit. Omit the download flag for an offline replay after caching.

```sh
python -m unittest tests.test_telo_chromatin
python -m studies.telomere.chromatin.replay ~/.cache/telobench-chromatin --download
```

The ZIP also accepts `python replay.py ~/.cache/telobench-chromatin --download`. It includes code and aggregate results only. Source terms apply separately. Neither these measurements nor the transfer results identify telomerase activity, polymerase fidelity, cancer risk, causal protection or a safe way to alter ageing.
