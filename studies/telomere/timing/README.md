# Which chromosome end copies first?

[Interactive study](demo.html) · [Initial plan](PLAN.md) · [Initial scores](results.json) · [Timing and age tests](AGE.md) · [Transfer scores](age.json) · [Sensitivity checks](checks.json)

**Earlier telomere maps predicted which end copied first in every chromosome the third map could distinguish.** That means 12 agreements, zero reversals and five unresolved pairs among 17 chromosomes. These are chromosomes in human fibroblast studies. They do not represent 17 people. We found no clear improvement in a separate test of blood telomere differences across ages.

Both original papers reported timing conservation. The TeloBench contribution is a replayable comparison with independently measured regional DNA replication, chromosome-held-out fits, opposite-arm assignments, and a separate age-association outcome. The original spatial prediction fell short. This is an unranked retrospective analysis with prior knowledge of the literature and results. The local plans are not independently timestamped registrations.

## Data and outcome

* Training uses [Arnoult et al.](https://doi.org/10.1371/journal.pgen.1000920), the order of mean replication times in Fig. 1E (IMR90+TT) and Fig. 4B (HCA2+T). The replay verifies the paper digest and reads a manual transcription of the order with ties at printed precision. Recheck the labels against these panels if auditing the transcription.
* Testing uses the control TP cells in [Piqueret-Stephan et al.](https://doi.org/10.1038/srep32510), [Supplementary Fig. S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC5009427.1/srep32510-s1.pdf). The replay extracts the vector rectangles by position and reads their order from the six-colour legend. The labels on 19q and 15p check the legend direction. One paper already compared its findings with the other. This is an independent source of measurements, not a newly blinded result.
* Use both arms on chromosomes 1–12 and 16–20. Sex chromosomes and grouped acrocentric arms are out. For each map, rank all 34 ends early to late. For ties use the number of lower values plus half the number equal, divided by the number of values. Test ranks only enter scoring. The timing score is mean squared error of these fractional ranks. Its square root has units of a fraction of the rank range. A gain of 10% means a tenth less squared error than the stated control.
* Independent regional inputs come from [UW ENCODE Repli-seq](https://genome.ucsc.edu/cgi-bin/hgTrackUi?db=hg19&g=wgEncodeUwRepliSeq) on hg19, all 16 [wave tracks](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeUwRepliSeq/) for 15 lines. Higher wave signal means earlier copying. Average the two BJ replicates, then give lines equal weight. The fibroblast summary uses BJ and IMR90. Measurements cover reference positions within 0–0.5, 0.5–1, 1–2 and 2–4 Mb of each end. Values reflect the mapped region, with gaps and smoothing. They are not measurements of replication in telomeric repeats. Line names overlap earlier experiments, and different studies can use related cell material.

## The test we set first

We asked whether measuring nearby DNA improved prediction over chromosome structure, more distant DNA and the other arm. [UCSC annotations](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/) supply arm side, log chromosome length, log arm length, terminal band stain, gap fraction, CpG island count and unique transcript start count. Counts and gap fraction use the outer 500 kb. The eighth input is mean track coverage there.

Adding the adjacent fibroblast timing to those eight inputs saved **7.0% [−10.8, 22.3]** versus structure alone. It saved 2.9% [−14.6, 18.1] versus using the other end and −6.1% [−26.3, 11.4] versus the 2–4 Mb region. A single slope using only adjacent timing did better than the combined fit but missed the uncertainty criterion. Adding adjacent timing and structure to a model already given a direct measurement in another line increased squared error by 57.8% [13.2, 119.2]. These results fail the initial test.

## What direct measurement added

The initial plan also included copying the average of both source maps. This simple rule gave rank correlation 0.736 and saved 55.4% [20.7, 74.0] versus always predicting the middle. It saved 53.6% [19.1, 73.1] versus fitted chromosome structure. The two source orders agree on direction in 16 of 17 chromosomes. Their sole disagreement, chromosome 16, is among the five test ties. If all five ties concealed reversals, 12/17 would still agree. Under fair, independent, exchangeable arm assignments, all 12 resolved pairs would agree one time in 4,096. Arms have systematic differences, so this is a reference calculation, not a test against every biological alternative.

The reverse comparison below was exploratory. We trained each earlier map to predict the other, in both directions, then used the average of the two predictors on TP. The model receives earlier measurements for the target chromosome only when explicitly testing the value of that information. Every fitted prediction excludes both ends of the target chromosome from coefficient fitting, standardization, response ranking and tuning. A prior rank is relative to the remaining chromosomes. The simple unfitted copy rule uses full source ranks. Ridge penalties minimize squared error with inner chromosome holdouts. All methods receiving the same measurements are compared on identical arms.

| Inputs before adding direct timing | RMSE before → after | Squared error saved, paired 95% range | Range after deleting and refitting one chromosome at a time |
|---|---:|---:|---:|
| Adjacent fibroblast region | 0.230 → 0.190 | 31.7% [8.6, 46.1] | 23.1–35.1% |
| Chromosome structure | 0.271 → 0.201 | 45.3% [29.0, 56.2] | 33.9–51.2% |
| Four regional averages across lines | 0.228 → 0.178 | 39.2% [16.0, 53.2] | 25.8–42.9% |
| Structure and four averages | 0.238 → 0.207 | 24.5% [16.8, 31.1] | 19.9–35.4% |

For the four-average model, swapping only the identity of the direct input at prediction time raised RMSE from 0.178 to 0.266. Among all 131,072 assignments of the two arms within each chromosome, 61 matched or beat the correct assignment. This is conditional on the fitted model and checks the importance of matching the end. Systematic short-arm versus long-arm differences can contribute.

**The direct map alone reached 0.176.** The four-average fit with direct timing did not outperform that simple control. A sensitivity analysis kept all 60 line-by-region features separate. Adding one direct column saved 16.8% [6.0, 24.4], falling to only 0.7% [−10.5, 9.9] when all eight structural variables were included too. A [subsequent change in relative penalty](PENALTY.md) gave the direct feature as much total squared scale as all other standardized columns combined. Gains rose to 39.5% [18.8, 50.9] and 43.6% [16.7, 62.2] respectively. The corresponding RMSEs were 0.179 and 0.172. These results show sensitivity to weighting. The latter rule was chosen after seeing the data and needs a fresh test.

## The ageing question

Can the timing map help predict which ends have a steeper association of telomere length with adult age? Reuse the [Jain et al.](https://doi.org/10.1038/s41467-026-71172-x) outcome, minus the batch-fixed age coefficient in Supplementary Data 7 for All of Us, restricting to the same 34 ends. Compute typical length from the median child measurement for each end in [Zhou et al.](https://doi.org/10.1038/s41467-026-78944-5), Supplementary Fig. 1hij source data. Do not reconstruct families. The forecast uses published estimates from the remaining chromosomes in the same target study. These are differences across ages in blood. Individual shortening rates remain unknown.

| Blood age coefficient model | Add the two earlier timing maps | Add TP instead |
|---|---:|---:|
| Typical length | −1.6% [−13.4, 7.1] | 1.1% [−13.0, 14.1] |
| Length, both studies’ counts and chromosome structure | 0.5% [−16.5, 10.7] | 3.3% [−17.0, 16.1] |
| Also include adjacent fibroblast timing | −12.7% [−34.6, 5.9] | −14.3% [−41.0, −0.5] |

The length-only control gave 4.20 base pairs per year RMSE. The earlier timing maps moved this to 4.23. The TP map gave 4.17. No model met the age test. Timing measures when DNA is copied. It cannot establish copying accuracy, cancer risk, telomerase activity or a safe intervention.

All reported intervals resample 17 whole chromosomes 10,000 times, preserving paired predictions. They condition on the fitted predictions, exclude uncertainty in the underlying experiments, and do not adjust for multiple comparisons. Chromosomes within a cell line need not be independent. No population-level uncertainty can be inferred from one TP map.

## Replay

Use the repository root and a fresh Python 3.13 environment. Allow 250 MB for the public sources in a private cache. No participant records or source documents are bundled.

```sh
python -m pip install numpy==2.5.5 openpyxl==3.1.5 pyBigWig==0.3.30 pymupdf==2.3
python -m unittest tests.test_telo_timing
python -m studies.telomere.timing.replay ~/.cache/telobench-timing --download
```

In the ZIP use `python replay.py ~/.cache/telobench-timing --download`. The replay checks 24 source digests, rebuilds the aggregate scores and verifies the offline demo. After downloading, omit the download flag to replay offline. A changed public file stops the replay.
