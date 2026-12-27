# One diagnosis carries the result

[Try the offline comparison](demo.html) · [Initial plan](PLAN.md) · [First results](results.json) · [Follow-up](SPARSE.md) · [Stress tests](ROBUST.md)

**The broad prediction failed.** Population telomere associations did not reliably improve forecasts for groups of rare TERT variant carriers. An exploratory model that gives noisy counts less weight looked much better against local control rates. One already known association with pulmonary fibrosis explained 90% of its US improvement and 95% of its UK improvement. This research does not change BioTwinBench rankings.

## What we tested

We used [Niewisch et al., S1 Appendix, Table C](https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1012352) to predict recorded diagnosis frequencies in 138 US DiscovEHR and 203 UK Biobank carriers from the other cohort and local control rates. The studies had 160,680 and 457,261 controls respectively. We used only the aggregate table. Recorded diagnoses can overlap, and ascertainment, follow-up and demographic composition can differ. This question concerns crude proportions in those groups. It cannot estimate future risks for a person.

We added two associations per diagnosis from [Nakao et al., All of Us, Supplementary Table 4](https://doi.org/10.1038/s41588-026-02567-1). One uses a genetic score for blood telomere length. The other uses variation in measured blood telomere length remaining after accounting for that score. Both are proxies from the European ancestry analysis. Neither directly measures telomerase activity in the carriers. We matched all 24 planned categories from 34 source rows across 11 families. The [mapping](PLAN.md) omits broad, overlapping or poorly matched diagnoses. Some categories combine several overlapping codes by inverse variance weighting. This is an approximation with no assumption of independent estimates. We did not audit participant overlap across studies.

We wrote the plan locally after reading published conclusions and before computing these comparisons. We held out one diagnosis family at a time and selected penalties inside each training split. Test outcomes from that family never fit its model. Both directions reuse the same data. Published control rates remain available for the held-out family. This is a retrospective test across diseases with very few events. In the US, 17 of 24 categories had at most two recorded cases among carriers. In the UK, 16 did.

| Model | US deviance | UK deviance |
|---|---:|---:|
| Local controls | 45.74 | 85.77 |
| Copy the other cohort’s odds ratios | 53.94 | 47.82 |
| Refit by case mix | 67.04 | 105.19 |
| Add the other cohort’s carrier association | 68.43 | 94.92 |
| Also add both population telomere associations | 63.86 | 99.15 |
| Exploratory model for sparse counts | 25.76 | 51.77 |

Lower total binomial deviance means better predictions. Adding both population associations reduced deviance by 6.67% in the US and increased it by 4.45% in the UK. The one-sided shuffle results were 0.165 and 0.842. Adding the other cohort’s carrier association to case mix also failed the two-direction standard. See [all variants and omissions](results.json).

## Why the follow-up looks stronger

After scoring, we tried a model that usually predicts the control rate. It allows a large shift when the source counts give enough evidence. Before seeing a source count it gives each diagnosis a 10% chance of a shift drawn from a centered normal distribution on log odds with standard deviation 1.5. We average over the resulting distribution using the destination control rate. No destination carrier counts enter the calculation. [Alternative assumptions](sparse.json) matter. Simply copying all odds ratios did better in the UK.

| Reduction in deviance | US target | UK target |
|---|---:|---:|
| Against local control rates | 43.68% [−0.59, 75.42] | 39.64% [1.94, 71.08] |
| Same comparison without pulmonary fibrosis | 7.38% [−4.40, 24.35] | 3.58% [0.93, 6.07] |
| Against copying only the pulmonary fibrosis odds ratio | 9.47% [−1.73, 26.49] | 1.40% [−6.49, 5.36] |

Local control rates would predict about 1.4 US and 1.5 UK pulmonary fibrosis cases. The exploratory model predicted 11.3 and 8.7. The observed counts were 9 and 13. That one correction explains most of the reduction in total deviance. Excluding it changes both the numerator and denominator of the relative comparison.

Brackets give the middle 95% of 10,000 paired resamples of diagnosis families with predictions held fixed. These describe sensitivity to which conditions we score. They do not quantify participant sampling uncertainty. Shuffling source evidence within solid cancer and other diagnoses gave exploratory one-sided values of 0.0066 and 0.0138. Without pulmonary fibrosis these rose to 0.0392 and 0.1098. Diagnoses may differ even within strata. We selected this model after inspecting scores and made no multiplicity correction. An independent numerical integral agreed with the model’s grid to within 0.000001 in probability. [Sensitivity results](robust.json)

## Could we check the size of the effect elsewhere?

The pooled adjusted pulmonary fibrosis odds ratio was 8.90 [5.70, 13.88] using an inverse variance summary of the two published estimates. This separate comparison uses adjusted study estimates. It does not enter the crude frequency scores above.

We sought a corresponding loss-of-function estimate in [Kousathanas et al., 100,000 Genomes Project](https://pmc.ncbi.nlm.nih.gov/articles/PMC12703957/). The planned document index 14 corresponds to Supplementary Table **14**, correcting the tentative number 15 in [the follow-up plan](SPARSE.md). Its gene-level results omit the odds ratio for the selected definition and two others. Only FD gives an estimate, 1.12 [1.08, 1.16]. A separate collapsed subset analysis in Supplementary Table 13 gives 39.8 [0.66, 2391] for loss of function. The definitions, scales and recruitment differ. Neither substitutes for the missing comparison. The magnitude remains unvalidated.

A stronger test needs another independently recruited carrier cohort reporting the same variant definition, diagnosis ascertainment, age strata and controls. Freeze the sparse rule and compare it with borrowing for pulmonary fibrosis alone before scoring. A gain restricted to that one diagnosis cannot establish a general aging mechanism. These data cannot test telomerase activation, polymerase errors, cancer prevention or lifespan extension.

## A second test across genes

[Analysis plan](GENES.md) · [Ten estimates, intervals, exclusions and held-out errors](genes.json)

We asked whether rare genetic changes associated with shorter blood telomeres in the [UK Biobank analysis by Codd et al., Supplementary Table 7](https://doi.org/10.1038/s41588-021-00944-6) help predict the gene-level lung associations in [Dressen et al., Table 4a](https://pmc.ncbi.nlm.nih.gov/articles/PMC6487850/). Dressen compared 1,510 idiopathic pulmonary fibrosis cases with 1,874 controls from other clinical trials. Of 20 candidate genes, eight lacked an exact blood match and two more lacked a lung estimate. We retained ten including genes with wide intervals. Blood associations use loss-of-function scores. Lung associations use a different set of rare protein-altering variants. Aggregate gene statistics cannot link a particular person’s measurement to a clinical outcome.

The rank correlation between shortening and the lung odds ratio was **0.842**. The study question and some famous associations were known. We checked whether that pattern could improve a forecast. Each fold fits nine genes and predicts the tenth gene’s log odds ratio, giving all ten the same weight. Our comparison adds a signed shortening estimate to each model. Lower mean squared error is better.

| Starting predictors | Starting error | With shortening | Error reduction |
|---|---:|---:|---:|
| Variant frequency and count | 1.395 | 0.445 | 68.09% |
| Also flag TERT, PARN and RTEL1 | 0.622 | 0.542 | 12.84% |
| Also include absolute size of the blood effect | 0.373 | 0.375 | −0.37% |

**The direction of the blood effect failed the planned test.** The 12.84% reduction had a paired gene resampling range of −115.56% to 36.57%. Of 30,240 assignments that preserve the three-gene grouping, 2,583 did at least as well (0.0854). Dropping TERF1 before refitting changed the reduction to −31.19%. Dropping all three previously studied genes yielded a 44.29% reduction among the seven remaining genes. Across penalties 0.1, 1 and 10, even the sign of the final comparison changes. The sample is small, selected and sensitive to individual genes. Finding agreement in ranks here does not validate a biological pathway. Neither blood effect nor its absolute size is a clinical prediction.

## Replay

From the repository root with Python 3.14, run these commands in a clean virtual environment.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_carriers
python -m studies.telomere.carriers.replay ~/.cache/telobench-carriers --download
```

The replay verifies the four study plans and five public sources by SHA-256, recomputes all four reports and checks the offline demo. Omit the download flag for subsequent runs. The [source list](sources.py) pins the exact documents. The [simulator](../../../biotwinbench/simulators/telomere_carriers.py) works on counts and associations only. The standalone distribution includes the code and derived results. Study sources remain subject to their own terms.
