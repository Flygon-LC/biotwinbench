# TeloBench · Can other tissues predict a hidden telomere reading?

**A one-factor estimate reduced error on five internal tissues by 10.7% and on seven additional tissues by 9.7% against demographic and laboratory controls.** It beat separate ridge fits, including models that used all the other measurements. A simple pooled statistical rule did just as well. The blood and skin test missed its target. Mutation counts failed to improve telomere estimates in an outside blood-cell study.

[Explore the comparisons offline](demo.html) · [Simulator](../../../biotwinbench/simulators/tissue_telomeres.py) · [First test](PLAN.md) · [Internal measurements](INTERNAL.md) · [Transfer](TRANSFER.md) · [Mutation study](COLONIES.md)

This research extension leaves all competition scores and submissions unchanged. It estimates missing measurements taken around the same time. It does not forecast an individual's aging, telomere attrition, telomerase activity, proofreading errors or cancer. The [GTEx investigators](https://doi.org/10.1126/science.aaz6876) already reported positive tissue correlations. The contribution here is a reproducible test of how much they help prediction, under what sampling conditions, and how little model complexity is needed.

## Replay

Use Python 3.11+ and NumPy from the science extra. From a source checkout, choose an empty local data directory outside the repository. Only the two commands with the download option use the network. Remove that option for offline replays. The expected SHA-256 digests are in [sources.py](sources.py) and [colonies.py](colonies.py). An existing mismatched file fails verification.

```sh
python3 -m pip install -e '.[science]'
data="$HOME/.cache/biotwinbench/tissue-study"
python3 -m studies.telomere.tissues.evaluate "$data" --download --check
python3 -m studies.telomere.tissues.internal "$data" --check
python3 -m studies.telomere.tissues.transfer "$data" --check
python3 -m studies.telomere.tissues.adaptive "$data" --check
python3 -m studies.telomere.tissues.colonies "$data" --download --check
python3 -m studies.telomere.tissues.moments --check
python3 -m studies.telomere.tissues.lymphocytes --check
python3 -m studies.telomere.tissues.demo --check
python3 -m unittest tests.test_tissue_telomeres
```

Omitting the check option prints aggregate JSON for each analysis. The demo command without that option rebuilds the standalone HTML. The results are rounded to seven decimal places. There are no participant records or donor keys in the archives. Use the source portals for the data and their terms.

## What was held out

The [eGTEx portal](https://gtexportal.org/home/downloads/egtex) supplies 6,391 relative telomere readings from 952 donors and [GTEx v8](https://gtexportal.org/home/downloads/adult-gtex) supplies public age band, sex and circumstances of death. The signal is a relative assay readout, in natural log units here. The study's original QC, DNA concentration and specimen selection matter. Container labels are available even for a masked reading.

A deterministic hash divides donors into training and test sets. Every prediction hides one reading, retaining eligible contemporaneous readings and metadata. A person can contribute several masks. Each model learns the tissue baseline from training donors, with tissue-specific linear age band, sex, Hardy category and intercept and a regularized shared container offset. Subtract this baseline and divide by training residual SD within tissue. Source and target must be on separate containers. The calibration is specific to this collection, including postmortem metadata.

The first panel had 482 training donors with any relevant reading. Of these, 144 had qualifying blood, skin and target combinations. The first test used 154 other people. The five-tissue study was designed after the first failed and used a different 149 test people. The seven additional tissues were chosen after that result, on coverage and sex availability, and share 53 of the 149 people. The second set has its own calibration trained on its own tissues. The learned common correlation remains frozen. The locally written plans are in analysis order and hashed in each archive. No outside party registered them. Public data, sequential analyses and known associations make this exploratory.

## Results

Percent reduction in mean normalized squared log error. Positive favors the linked estimate. Each tissue's MSE is divided by its demographic and container control MSE before averaging tissues equally. The reduction is 100 times one minus the ratio of those averages. Brackets show paired 95% percentile ranges from 5,000 resamples of whole held-out donors with fixed fits. They omit training uncertainty, possible shared batch effects across donors and adjustment for multiple analyses. Tissue rows in the demo are descriptive.

| Comparator | Five tissues, 149 people, 561 masks | Seven more, 120 people, 450 masks |
|---|---:|---:|
| Demographics and container | 10.69 [4.98, 16.02] | 9.69 [3.31, 15.78] |
| Availability indicators only, plus baseline | 11.88 [6.17, 17.35] | 10.60 [3.77, 17.11] |
| One source selected by training correlation | 6.33 [0.71, 11.40] | 13.62 [5.44, 21.08] |
| Joint ridge per target | 4.37 [1.19, 7.50] | 10.65 [2.54, 18.98] |
| Ridge with squares and interactions | 6.18 [0.83, 11.16] | 11.36 [3.19, 19.92] |
| Pooled slope on source mean, added later | 0.71 [−0.23, 1.63] | −0.47 [−2.18, 1.27] |
| Fixed correlation 0.20, added later | −0.42 [−1.18, 0.38] | −0.26 [−1.19, 0.64] |

For the internal model, use at least two other internal tissues, at most one per container. Estimate a common residual correlation ρ = 0.168531 from distinct-container training pairs in the first panel, giving each donor equal weight. For k inputs, multiply their standardized sum by ρ / (1 + (k − 1)ρ). Convert back with the target's training SD and baseline. This is the optimal linear weight under equal unit variances and equal pair correlations. It assumes a shared donor component and independent noise. It makes no claim about which cells communicate. The controls use the same baseline, with target-specific ridge penalties chosen in five training-donor folds that rerun calibration. The single-source fit takes the available measurement with highest signed training correlation. A flexible fit on a small panel can lose to pooling simply because it estimates more coefficients.

* **Does identity matter?** Replacing each source independently by another person's residual on the same tissue and container increased error. Correct matching reduced error by 16.05% and 15.49% versus replacement on the eligible subsets. These are descriptive averages over eligible replacements. Shared handling, tissue quality, inherited starting length or other person-specific factors can produce this pattern.
* **Does it depend on masking one person many times?** One pseudorandom mask per person gave 8.08% and 10.90% lower total standardized squared error against baseline, with equal weight per donor. That diagnostic uses a different weighting. Removing container adjustment in the first panel still gave 11.75% under the original metric.
* **Where does transfer fail?** Sigmoid colon error rose 8.5%. With no prediction between the two brain regions the seven-tissue reduction was 7.83% [1.76, 14.00]. A post-scoring exclusion of all 53 recurring donors left 67 people with 261 masks. The reduction versus baseline fell to 6.55% [−0.97, 13.84]. This does not establish independent cohort replication.
* **Can less invasive samples substitute?** The separately planned blood and skin model transferred a slope from the other four target tissues. Across 467 readings, gain was 1.58% [−3.97, 6.88] versus baseline and −0.73% [−5.78, 3.76] versus blood alone. Stomach error rose 11.79%. These are different donors and available measurements from the internal test. Comparing magnitudes across those tests cannot establish a tissue hierarchy.

Full tables include each tissue's raw log RMSE, omissions and uncertainty in [first test](results.json), [five tissues](internal.json) and [transfer and extra controls](transfer.json).

## Three checks outside GTEx

**What happens when tissues agree more strongly?** [Daniali et al.](https://doi.org/10.1038/ncomms2602) measured leukocyte, muscle, fat and skin telomeres in 87 adults. [Figures 1 and 3](https://trn.tulane.edu/wp-content/uploads/sites/72/2020/05/Daniali-L-et-al-Nat-Commun-2013-4-1597.pdf) report rounded R² with negative age slopes and positive tissue slopes. We used signed square roots. The six values for this study in the “corr” column of the [review supplement](https://ars.els-cdn.com/content/image/1-s2.0-S1568163723001010-mmc1.xlsx) numerically match Figure 3 R². We therefore checked the original figures directly. We have not audited the rest of that review.

[Moment replay](moments.py) removes the linear age component from the correlation matrix and standardizes each residual using that study's summaries. For each hidden tissue it evaluates the quadratic error using the other three. The frozen weight gave 0.535 standardized error, versus 1 for zero, 0.300 for a simple mean and 0.294 for calibration based on observed source correlations. All 1,024 rounding corners tested preserved the large gap between frozen and mean. [Results](moments.json) include unadjusted values. These are algebraic checks using target group statistics. There are no individual predictions, held-out people or sampling intervals here. Assay and scale also differ.

A post-scoring [adaptive variant](adaptive.py) estimates the common correlation from only the available source pairs in GTEx training donors, after joint technical calibration. The gains over an unshrunk mean were 15.56% and 17.53%. Its differences against frozen weights were unresolved in [both panels](adaptive.json). A fresh cohort would need to test this choice.

**Can we reconstruct change if other cells have already been measured at follow-up?** [Lin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4764743/) report correlations for 39 women at baseline, 18 months and for changes corrected for regression to the mean. In this exploratory [matrix replay](lymphocytes.py), mask one change among four sorted lymphocyte types. Exclude the mixed PBMC sample to avoid reusing cell types in a mixture. Set each weight using only correlations among the other three cell types at baseline. Evaluate the weights on the published change correlation matrix. Averaged across targets, standardized squared error was 0.750 versus 1 for zero, 0.789 with frozen GTEx weights, 0.811 for an unshrunk mean, 0.829 for the single strongest baseline correlate and 0.875 for baseline ridge with penalty 0.1. B cells alone scored 1.004. For the 18-month levels the single-source rule won. [Full results](lymphocytes.json) include the mixed sample sensitivity. The same 39 people contribute to both matrices, published values are rounded, and the corrections and standard deviations use the study population. There is no individual validation or uncertainty estimate. This calculation needs the other cells’ **observed changes**. Those three tables alone lack the cross-time covariances needed for a general baseline-only forecast. A [follow-up calculation](../serial/README.md) uses two more supplementary tables and uncorrected change to recover pooled error for symmetric linear forecasts under explicit assumptions.

**Do the molecular relationships transfer?** The [Mitchell et al. study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9177428/) supplies [public colony summaries](https://github.com/emily-mitchell/normal_haematopoiesis/blob/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/3_mutation_telomere_analysis/input/Summary_cut.csv). Applying the original crypt ridge control to 2,039 eligible blood-cell colonies from seven people increased error by 7.02% for relative telomere contrasts and 11.90% for insertion/deletion contrasts versus zero. Each sample is compared to other samples in its own donor, time, platform, cell and specimen group. These contrasts require other samples with measured outcomes.

Even refitting on the other six people, adjusted mutation counts increased telomere error by 0.33% over sequencing depth alone, and adding the telomere estimate to substitutions and depth increased indel error by 0.08%. Neither addition helped any donor on adjusted counts. Raw counts gave mixed results close to zero. See [protocol](COLONIES.md) and [full results](colonies.json). Seven donors, missing estimates, technical measurement error and different tissue biology limit this test. Mutations reflect many processes. These data do not isolate a polymerase mechanism.

## What would change the conclusion

The next decisive test would hold out an entire collection with repeated measures, fit calibration on earlier measurements only, and ask whether another tissue helps predict subsequent change beyond a refit using the target's own history and a pooled statistical baseline. No part of this study tests unlimited cell division, telomerase activation or safe cancer prevention.
