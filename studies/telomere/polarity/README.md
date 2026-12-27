# Can a better forecast still lose to zero?

[Interactive results](demo.html) · [Plan](PLAN.md) · [Taiwan addendum](TAIWAN.md) · [Scores](results.json) · [External results](external.json)

**Yes.** On 105 new variants, adding a blood telomere estimate cut the error of a lung adenocarcinoma forecast by 25.3%. Yet the combined model had 52.5% more error than predicting zero association at every site. We saw the same reversal on 207 weaker sites. Neither the original model nor our subsequent calibration established a reliable benefit from a telomere measurement.

This is an unranked TeloBench test of genetic associations across groups. The unit is a genetic variant. We predict how strongly each allele is associated with a diagnosis, measured in log odds. A zero forecast means no association between that variant and the diagnosis. It says nothing about whether people develop the disease. The forecast is a statistical component of the research simulator. It does not model an intervention, telomerase activation, polymerase errors, an individual's cancer risk or lifespan.

## What changed when we added blood data?

We began with published estimates for two other lung diseases, squamous cell carcinoma and idiopathic pulmonary fibrosis. Our first model fits a coefficient for each. Our second model adds a US blood telomere coefficient for the variant and refits both lung coefficients. We did the same comparison for each diagnosis using the other two as predictors. The first set holds out a whole chromosome at a time. We then fit all initial sites and froze the equations for the two new sets.

| Adenocarcinoma forecast | Initial 106 | New 105 | Weaker 207 |
|---|---:|---:|---:|
| Error of zero | 4.224 | 0.907 | 1.062 |
| Error of lung studies alone | 2.322 | 1.853 | 1.605 |
| Error with blood added | 2.303 | 1.384 | 1.321 |
| Improvement over lung studies alone | 0.83% [−11.64, 11.82] | 25.32% [16.05, 34.33] | 17.75% [10.50, 24.70] |
| Improvement over zero | 45.48% [13.18, 60.23] | −52.54% [−101.60, −17.45] | −24.35% [−46.12, −4.91] |
| Adding signed blood effect to a larger regression | 8.84% [−3.41, 18.88] | 8.11% [1.43, 14.27] | 6.08% [3.91, 7.95] |

We divide each forecast error by the target study's standard error, square, then average. Improvement is 100 times one minus the ratio of new to comparison error. Negative values mean worse predictions. The larger regression already has sign and absolute magnitude separately, allele frequency and indicators and interactions for known regions. See [equations and scoring](../../../biotwinbench/simulators/telomere_polarity.py). Brackets show the middle 95% of 10,000 paired chromosome resamples with predictions fixed. These describe dependence on the regions sampled. They omit refitting, sampling of participants and selection across the many analyses tried in this project.

**The initial test failed.** A blood-only fit pointed in opposite directions for fibrosis and adenocarcinoma. Longer blood telomeres corresponded to higher adenocarcinoma and lower fibrosis log odds. For adenocarcinoma, blood alone cut error versus zero by 38.15% [5.96, 52.80]. Adding blood to the lung-only fit gained just 0.83% with a sign randomization P of 0.2244. Removing five established regions changed that gain to −1.70%. Removing strand-ambiguous variants gave −1.02%. Dropping just rs4691069 from scoring gave −1.49%. The [second solver](audit.py) recomputes the errors and [marker influence](audit.json).

For squamous carcinoma, adding blood changed error by −1.45%, −6.52% and −4.74% in improvement units. The initial difference between the two cancers was 2.27 percentage points [−14.05, 17.67]. We cannot establish specificity. For fibrosis, the corresponding gains over the two cancers were 42.08%, 17.27% and 19.11%. Both later fibrosis forecasts also lost to zero. These are the same fibrosis estimates examined in the preceding analysis.

## Two exploratory checks after scoring

1. **Keep the new weights and hide the blood result for each new site.** The full fit reduced the coefficients on squamous carcinoma and fibrosis from 0.518 and −0.367 to 0.442 and −0.227, and assigned 0.351 to blood. Setting the blood input to zero at prediction time increased the gains to 28.70% and 19.64%. The training fit still used blood. Adding back the site-specific measurement changed performance by −4.74% [−12.36, 2.42] and −2.35% [−9.35, 4.51]. Even halving the original lung-only predictions beat the full model on both panels. [Results](diagnostic.json)
2. **Reduce forecast size before transferring.** We fitted a single multiplier between zero and one per model on the 105 sites, minimizing weighted error. We chose this analysis after seeing all results. The fitted multipliers were 0.190 for the combined forecast and 0.135 for lung-only. On 207 sites this cut combined error by 21.87% [10.40, 31.21] versus its original size. Against the equally recalibrated lung-only forecast it gained just 1.21% [−0.27, 2.59], and against zero 2.84% [−0.97, 6.19]. This candidate correction needs a fresh test. [Code](diagnostic.py) · [Calibration](calibration.json)

## A separate population

We applied the adenocarcinoma forecasts without using Taiwanese targets in any fit. Taiwanese participants and the European study populations can differ in allele frequencies, correlations between variants, sampling and diagnostic protocols. The [Taiwan study](https://www.ebi.ac.uk/gwas/studies/GCST90726610) has 1,514 cases and 6,628 controls. We removed strand-ambiguous pairs and required exact base and allele matches. The primary comparisons below use the original predictions.

| Matched variants | Chromosomes | Gain over lung-only | Gain over copying European adenocarcinoma | Gain over zero |
|---|---:|---:|---:|---:|
| 33 | 17 | 4.48% [−8.51, 16.36] | 15.04% | 15.75% |
| 24 | 10 | 7.85% [6.08, 36.42] | 10.16% | −5.78% |
| 67 | 17 | −0.05% [−7.02, 7.33] | −27.19% | 2.35% |

Only the final panel met the size threshold. No panel passed the external standard. On the final panel, the exploratory recalibration changed the combined forecast's gain over the recalibrated lung-only model to 0.23% [−1.59, 2.55]. The data cannot distinguish a small benefit from noise.

## Sources and scope

* [McKay et al.](https://pubmed.ncbi.nlm.nih.gov/28604730/) contributed the [adenocarcinoma](https://www.ebi.ac.uk/gwas/studies/GCST004744) and [squamous cell carcinoma](https://www.ebi.ac.uk/gwas/studies/GCST004750) studies, with 11,273 and 7,426 cases and overlapping controls. The direction of association is already in the [published literature](https://elifesciences.org/articles/83118). The new question here is whether the coefficient helps forecast missing associations beyond alternative models.
* [All of Us blood results](https://doi.org/10.5281/zenodo.16689623), [UK marker selection](https://doi.org/10.1038/s41588-024-01884-7), [Codd et al.](https://doi.org/10.1038/s41588-021-00944-6) and [clinical fibrosis](https://www.ebi.ac.uk/gwas/studies/GCST90984755) come from the earlier public TeloBench fibrosis replay. We reuse extracted blood and fibrosis summaries and inherit their selection limits. Separation here means distance on the genome. All three European panels use the same studies. Summary data cannot exclude all overlapping participants.
* GWAS Catalog entries used here are listed under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Selected UK and US blood summaries are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected subsets, harmonized effect alleles and computed derived estimates. No participant data are included. The repository license applies to code.
* [Matched records](matched.json) contain identifier, chromosome, GRCh38 base, scoring allele, minor frequency, region flag, ambiguous-pair flag, signed blood coefficient, then log odds and standard error pairs for adenocarcinoma, squamous carcinoma and fibrosis in that order. See first-failure exclusions for each set. All cancer estimates in [the first extract](cancer.json) follow the original blood coding before alignment to the minor allele. [Taiwan estimates](taiwan.json) use the scoring allele.

## Replay

Open [demo.html](demo.html) directly. From the repository root or the extracted ZIP in a fresh Python 3.14 environment run the following.

```sh
python -m pip install numpy==2.5.4 openpyxl==3.1.5
python -m unittest tests.test_telo_polarity
python -m studies.telomere.polarity.replay
```

The default replay runs offline. To verify the three original cancer tables, use `python -m studies.telomere.polarity.replay --sources ~/.cache/telo-cancer --download` with 1.04 GB available. Omit the download flag to check an existing cache. This verifies source checksums and checks the European signs independently against original effect columns. For original blood and fibrosis sources use the separate fibrosis replay.
