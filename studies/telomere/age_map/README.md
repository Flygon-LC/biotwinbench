# Which chromosome ends vary most with age?

[Interactive comparison](demo.html) · [Primary results](results.json) · [End-by-end predictions](pairs.json) · [Source audit](audit.json) · [Reversals](stress.json)

**A measurement taken in a different population helped predict which chromosome ends have steeper age slopes in adult blood.** Estimated error fell from 5.08 to 4.13 base pairs per year against the stronger of two anatomy models. A straight line using the same measurements scored 4.16. The reverse transfer to a family age contrast failed. Neither blood profile clearly helped forecast [later changes in cultured cells](#does-the-age-result-survive-a-chronological-test).

These are differences across ages within samples. They cannot tell us how fast an individual's telomeres shrink. We have no new evidence about telomerase, polymerase fidelity, cancer, or an intervention. The benchmark standings stay frozen.

## What we tested

[Jain et al.](https://doi.org/10.1038/s41467-026-71172-x) already reported a relation between typical telomere length and age coefficients in All of Us. Our question is how much an **external** length profile helps on a chromosome whose age estimates we hide. We knew the papers and had used some length rankings in an [earlier study](../endmap/README.md). The [primary plan](PLAN.md) records what we saw before comparing predictions. All plans are local, retrospective and lack independent timestamps.

* For 39 ends on 22 autosomes, take the median of the child measurements for each end in [Zhou et al.](https://doi.org/10.1038/s41467-026-78944-5), GA4K, Supplementary Fig. 1hij in the [source files](https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip). These are pooled measurements in a family cohort. The rows and ends need not represent independent children. No families were reconstructed.
* For that end in All of Us, predict minus the coefficient of age in [Supplementary Data 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC13195165.1/41467_2026_71172_MOESM3_ESM.xlsx) with batch modeled as a fixed effect. Larger values mean a steeper negative association. The estimates cover 382 to 1,305 observations per end. Figure 6a describes a sample of 2,311. The five acrocentric short arms lack estimates.
* Hide a chromosome, including both ends when available. Multiply each hidden end's child median by the sum of the remaining adult slopes divided by the sum of the remaining child medians. This [one-scale model](../../../biotwinbench/simulators/telomere_age_map.py) uses adult data from other chromosomes. It requires calibration in the target study.
* Refit the average, a free line on child length, and separate linear and quadratic ridge regressions with arm side, arm size and chromosome size from [Wise et al., Table 2](https://doi.org/10.1371/journal.pone.0006013). Refit with and without length. Tune each penalty by chromosome holdouts within each training set. Training data alone set location and scale. Quadratic fits include all pairwise products of centered columns. Ends have equal weight.
* Reductions are 100 × (1 − model mean squared error / comparator mean squared error). Brackets show 95% percentile ranges across 10,000 paired resamples of chromosomes holding predictions fixed. These leave out uncertainty over participants and model fitting. The same people may contribute to several ends. The 22 chromosomes are a finite set and the intervals describe sensitivity to their mix. The full deletion check refits everything after omitting each chromosome in turn.

## Did the outside measurement help?

| Model | Comparison | Squared error saved, % | Range after individual chromosome deletions, % |
|---|---|---:|---:|
| One scale | Average | 36.2 [20.1, 49.3] | 32.3 to 40.2 |
| One scale | Linear anatomy | 38.2 [21.3, 49.9] | 34.9 to 43.0 |
| One scale | Quadratic anatomy | 33.7 [9.8, 48.2] | 18.3 to 37.3 |
| Add length to linear fit | Linear anatomy | 35.5 [3.9, 54.7] | 29.9 to 46.3 |
| Add length to quadratic fit | Quadratic anatomy | 20.8 [7.7, 35.8] | 5.7 to 22.8 |
| One scale | Free line on length | 1.1 [−17.7, 20.0] | −4.0 to 4.3 |

The profile passed the planned anatomy comparisons. The one-scale rule showed no clear advantage over a free line or both refits given the same profile. Adding length after including measurement counts from both studies saved 28.8% [−12.2, 52.3] for the linear fit and 11.7% [−14.2, 34.2] for the quadratic fit. The stricter criterion failed. With both imaging profiles and child measurement dispersion included as well, the gains fell to −0.8% and +0.4%.

Changing the source to parent medians gave 4.17 bp/year. With child medians, alternative batch adjustments gave 4.15 and 4.22. Using approximate slopes from the plot gave 4.56 versus 5.90 for the average. These reuse the same adult study.

## Where the profile breaks

* **Specificity.** None of 9,999 shuffles within side and arm-size groups matched the observed error (plus-one fraction 0.0001). Swapping all 17 paired ends increased error, with the correct assignment saving 40.6% relative to that swap. The [later exact check](PAIR.md) tried every within-chromosome assignment. 3,417 of 131,072 matched or beat the real one. That fraction rose above 5% when chromosome 3, 5 or 18 was removed separately. The rule identified the steeper end only 10 times in 17 pairs (one-sided sign probability 0.315). The squared-error result depends on the size of differences. At 3q it predicted 18.97 versus 5.98 observed.
* **Measurement method.** The [exploratory checks](STRESS.md) substitute two imaging profiles for sequencing. Relative to the average they saved 16.7% [−3.2, 39.5] with Wise and 26.5% [12.6, 43.8] with the healthy group in [Samassekou et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3114248/). These change the input and share a single outcome study. Versus a free line on the child measurement standard deviation, the primary rule saved 24.1% [2.9, 41.0].
* **Units.** The child length profile correlated 0.63 with the magnitude of the adjusted adult age slope but only 0.21 with minus the adult age correlation and −0.33 with minus the family age correlation. The [Karimian](https://pmc.ncbi.nlm.nih.gov/articles/PMC12425158/) order tabulated in Zhou Fig. 1d gave 0.52, 0.13 and −0.28 on 38 ends. In simple regression the slope equals the correlation times the ratio of outcome and predictor standard deviations. Differences in scale can matter. On minus the adult Pearson correlation, the rule lost 6.1% versus the average. The other adjusted associations in the workbook gave −7.9% for sex and +0.4% for smoking. These are different outcomes with different noise levels.
* **Population.** Predicting the GA4K difference between child and pooled parent medians from All of Us age slopes increased error by 91.1% [35.1, 189.6] versus the average. On minus the GA4K age correlation the increase was 172.7% [89.3, 309.3]. Neither imaging map succeeded on either target. These are imperfect checks. The cohorts differ in age span, family structure, sampling and assay depth. A cross-generation difference cannot stand in for years of change in one person. We have no second independent cohort with the same adjusted slope outcome here.

The follow-ups used the primary results to select questions and have no multiplicity correction. A useful next test would freeze this rule and measure its error on repeated chromosome-specific readings from the same adults in a separate cohort.

## Workbook audit

In the pinned Jain workbook the **unadjusted** coefficient, standard error and P value repeat exactly across the sex, smoking and age sheets for all 39 ends. None of the three adjusted sections repeated in that way. We excluded all those unadjusted triples from prediction.

For conventional unweighted simple regression with an intercept on the same sample, coefficient divided by standard error should equal r × sqrt((n − 2)/(1 − r²)). No tabulated unadjusted age ratio agreed within 1%. Three had a different sign. We also read the dots, axis ticks and interval lengths directly from the vector drawing in [Figure 6a on page 9](https://pmc-oa-opendata.s3.amazonaws.com/PMC13195165.1/PMC13195165.1.pdf#page=9). The printed counts agree for every label. For each plotted slope the interval half-width times the implied ratio divided by the slope agreed with the corresponding 97.5th percentile of Student's t within 0.00030. These figure estimates are approximate and correlate 0.973 with the adjusted table slopes. The checks establish a discrepancy in this file. They cannot identify its cause, certify the adjusted estimates or correct the authors' data.

[Audit details](audit.json) use signed slopes and t values. [Plot rows](pairs.json) use positive magnitudes in the order observed, one scale, quadratic anatomy, free line, average. Derived figure measurements and transformed predictions use Jain et al. (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original inputs remain with their publishers. Use public materials under their respective terms, including [Zhou et al.](https://creativecommons.org/licenses/by-nc-nd/4.0/). Keep the source files private.

## Replay

In the extracted research bundle, use Python 3.11 or newer and the pinned packages in its README. The ZIP contains no source workbooks or individual predictions. These commands check all seven source digests, including a hash of canonical table cells for the web table. Omit the first command after the initial download.

```sh
python replay.py --age-only --download
python replay.py --age-only
python -m unittest tests.test_telo_age_map
```

From a full checkout the modules run directly with the same data directory.

```sh
python -m studies.telomere.age_map.evaluate ./inputs --download --check
python -m studies.telomere.age_map.audit ./inputs --check
python -m studies.telomere.age_map.stress ./inputs --download --check
python -m studies.telomere.age_map.pairs ./inputs --check
python -m studies.telomere.age_map.timecourse ./inputs --download --check
python -m studies.telomere.age_map.demo --check
```

## Does the age result survive a chronological test?

**No clear improvement.** The [time check](TIME.md) was planned after the age results. In a series of human cells from [Schmidt et al.](https://doi.org/10.1038/s41467-024-48917-7), use the first four measured stages to forecast the last two without fitting on any future values. Estimate a shared decline from a straight line through the four across-end averages against cumulative population doublings. Anchor each prediction at the fourth measurement. Compare a uniform decline with the same decline scaled by an end's profile value divided by the profile mean. The per-end trend fits each end separately. The score pools both horizons and 39 ends equally.

| Forecast for end means | RMSE in base pairs | Squared error saved vs uniform, % | First and second horizon, % |
|---|---:|---:|---:|
| No change | 1067.2 | −105.6 [−154.2, −66.3] | −156.0, −99.6 |
| Uniform | 744.3 | 0 | 0, 0 |
| Per-end trend | 792.9 | −13.5 [−40.7, 14.5] | −4.1, −14.6 |
| Child lengths | 743.5 | 0.2 [−3.9, 4.3] | 0.9, 0.1 |
| Adult age slopes | 744.0 | 0.1 [−8.7, 7.8] | −10.5, 1.3 |
| Fourth-stage lengths | 703.2 | 10.8 [−1.1, 22.4] | −3.9, 12.5 |

None met the chronological criterion. Switching to medians gave a 13.5% [3.5, 23.7] reduction for the local profile, again with a loss at the first horizon. The local starting point is also used in the measured change. Measurement noise can therefore contribute to this result.

Separately, we let controls learn actual changes on other chromosomes. Adding both blood profiles to refitted anatomy, initial length and count models *increased* error by 2.1% for linear and 8.4% for quadratic fits. In [McCaffrey et al.](https://doi.org/10.1101/gr.222422.117) the corresponding losses were 0.1% and 0.8% on 25 ends. The two series share a cell-line origin, with different histories and measurements. This is a limit on transfer to cultured cells. It leaves the question of adult human trajectories open.

The [time results](timecourse.json) also include the 25-end restriction in Schmidt. Ranges use paired chromosome resampling and hold the two future observations together. Our [earlier work](../endmap/FINDINGS.md) used these series for other comparisons. The data are from the [Schmidt summary workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM5_ESM.xlsx) and [McCaffrey Table S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC5668947.1/supp_gr.222422.117_Supplemental_Table_S1.docx).
