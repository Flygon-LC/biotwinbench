# When two clocks disagree

[Interactive experiment](demo.html) · [Simulator](../../../biotwinbench/simulators/telomere_clocks.py) · [Original results](results.json) · [White cell checks](cells.json) · [Equal calibration](shift.json) · [Second implementation](check.py)

**A difference between two DNA methylation clocks helped estimate a telomere measurement in a second US survey. It failed to improve the estimate in Sweden.** In the Swedish follow-up sample, even choosing the best strength of this particular correction with the answers in hand could reduce squared error by only 0.15%. A separate model combining four clocks and the telomere test did not improve forecasts of later function.

Three retrospective analyses follow. We chose the clock difference after seeing the first results. The interactive experiment shows the third analysis, where the calibration rules are the same across countries. The research is exploratory and carries no leaderboard points. Earlier studies used overlapping measurements and outcomes in both populations. Local plan digests check for edits. They cannot establish prospective registration, concealment or independent review.

## 1. From a mortality forecast to a later visit

[Initial plan](PLAN.md) · [Results](results.json)

We trained on 1,160 US adults in NHANES 1999–2000, then scored 1,230 other adults in 2001–02. The outcome was death within ten years of the exam. The control included age, age squared, sex, age by sex, former and current smoking, and log creatinine, C-reactive protein and serum glucose. T/S is a qPCR ratio of telomere signal to a single-copy gene in blood. The clocks estimate aspects of aging from chemical marks on DNA. They include Horvath, Hannum, PhenoAge and GrimAge. [GrimAge was developed to predict mortality](https://pmc.ncbi.nlm.nih.gov/articles/PMC6366976/), so the association is expected.

Each entry below is the relative reduction in mean squared probability error, also called Brier error. Positive means the additional inputs helped. The bracketed ranges resample sampling units within strata in both cycles 500 times, refitting the logistic models with the selected penalties fixed.

| Change to the fitted model | Later US survey, % [95% interval] | Weighted test, % | Reverse, % |
|---|---:|---:|---:|
| Add four clocks after T/S | +1.88 [−0.29, 3.55] | +2.07 | +0.73 |
| Add T/S after four clocks | +0.38 [−0.13, 1.05] | +0.17 | +0.21 |
| Use all four clocks in place of GrimAge, retaining T/S | −0.03 [−1.28, 0.49] | −0.16 | −1.29 |

With T/S and all four clocks, mean predicted risk was 26.0% and the published outcome occurred in 283 of 1,230 records (23.0%). Brier error was 0.13433, versus 0.13690 without the clocks and 0.13429 with T/S and GrimAge alone. Matching the clocks to the correct person beat all 999 age- and sex-matched reassignments. T/S beat 975 of 999. Reassigning values can degrade a fitted predictor even when refitting without that input works just as well.

Intervals on fixed predictions were narrower, with lower limits of +0.30% and +0.09% for the first two comparisons. A further check resampling one fewer survey unit in each stratum and rescaling multiplicities widened those intervals to [−0.33, 3.99] and [−0.04, 0.81]. The [sensitivity results](cells.json) include the DNA-weighted versions. We used equal individual losses for benchmarking, with WTDN4YR for weighted test comparisons. We make no national estimates. The uncertainty checks are approximate, with few survey units, fixed processing and shared survey protocols.

We then fit a single direction of risk from both US cycles, expressed in units of age- and sex-adjusted standard deviations of the four clocks and log T/S. Only those molecular coefficients transferred. Swedish training families supplied the trend and scale adjustments and fitted how strongly that score predicted each later measurement. The Swedish control included age, age squared, sex, age by sex, the time to the requested visit and all four initial functional measurements.

| Added to this control | Average reduction in squared error, % [95% interval] |
|---|---:|
| US mortality score from clocks and T/S | −0.26 [−2.10, 1.42] |
| US mortality score from clocks alone | −0.18 [−1.81, 1.37] |
| T/S alone | −0.04 [−2.32, 2.23] |
| GrimAge alone | −0.35 [−1.98, 1.07] |
| Four locally fitted clocks and T/S | −3.91 [−7.43, −0.72] |

These 169 people from 119 Swedish families had complete starting measures and later physiological age, cognition, functional aging and frailty at a median of seven years. Each outcome has equal weight after computing its own percent reduction. The US summary beat the local five-marker model by 3.49% but failed against the simpler history control. This comparison illustrates how adding too many columns can make a competing model look better. Holding out whole families, we refit standardization and chose ridge penalties separately within each training partition. The 2,000 family resamples here keep held-out forecasts fixed. They exclude training variation.

In a separate 247-person analysis with the initial telomere reading available, the four-clock mortality score improved later log T/S error by 1.56% [−1.63, 4.33]. A four-clock score trained specifically to estimate log T/S changed error by −0.03% [−2.42, 2.34]. None of the first analysis's decision rules passed.

## 2. What do the blood measurements share?

[Follow-up plan](CELLS.md) · [Results](cells.json)

The four-clock fit to US T/S placed opposite weights on Horvath and Hannum. We tested the difference of their standardized residuals alone. In the survey direction from earlier to later, that difference reduced same-visit log T/S error over age and sex by **5.45%**. After controlling for directly measured white cell percentages in both fits the reduction was **5.56%**. With methylation-derived proportions instead it was 5.20%. In reverse the respective gains were 3.93%, 4.03% and 3.81%. The complete blood count requirement left 1,155 and 1,225 people.

A different methylation measure, [DNAmTL](https://pmc.ncbi.nlm.nih.gov/articles/PMC6738410/), was designed to estimate telomere length. It reduced same-visit error by 10.62% in the later US sample. The qPCR reading and this proxy are distinct measurements. Adding that proxy to the four clocks and direct T/S worsened US mortality prediction by 0.78% in the later cycle. Improving reconstruction of another assay does not guarantee better forecasts of future outcomes.

The original Swedish contrast used both US surveys to estimate one coefficient. It increased error by 4.24% for the early measurement and 4.76% for the later one when initial T/S was hidden. It beat 506 and 855 of 999 reassignments respectively. The results include every pair of clocks. The Horvath–GrimAge contrast gave a positive estimate at follow-up, one of six pairs checked after seeing results. These comparisons leave multiple testing and differences in laboratory methods unresolved.

## 3. One US coefficient with the same calibration rules

[Final analysis plan](SHIFT.md) · [Results and curve coefficients](shift.json)

The comparison above used different training samples and different calibration procedures for the US and Swedish tests. We repeated it using the first US survey alone for the slope and learning the age and sex trends and scales separately inside five receiving-study folds. Survey sampling units and Swedish families stay intact. This time all eligible people can contribute regardless of blood count availability. The estimated slope was 0.158. Both the source fit and receiving calibration were repeated in 1,000 resamples using the same source slope across destinations in each draw.

| Destination | People | Reduction over trend, % [95% interval] | Versus refitted four clocks, % | Best possible reduction over trend, % |
|---|---:|---:|---:|---:|
| Later US survey, same visit | 1,230 | +2.98 [0.86, 5.12] | −1.90 | 3.12 |
| Sweden, same visit | 358 | −1.90 [−10.71, 3.78] | −2.25 | 0.28 |
| Sweden, later visit | 247 | −2.33 [−12.56, 3.81] | −8.24 | 0.15 |

The weighted US result was +2.26% [−0.20, 4.77]. The same-visit gap between study gains was 4.88 percentage points [−1.56, 14.17]. We cannot establish that the populations differ. The two Swedish tests overlap. The last row uses a median horizon of 7.1 years, includes elapsed time in the calibration, and hides the initial blood T/S throughout prediction. It addresses a different question from the earlier comparison with T/S visible.

**The curve in the demo is exact for these fitted forecasts.** Let e be the vector of actual log ratios minus trend predictions, d the transferred corrections and a a nonnegative multiplier. The percentage gain is

```text
100 × (2a ⟨e,d⟩ − a² ⟨d,d⟩) / ⟨e,e⟩.
```

The best possible multiplier is the larger of zero and ⟨e,d⟩ / ⟨d,d⟩. We use follow-up answers to calculate this descriptive ceiling. It is specific to rescaling this one correction on these samples. Other predictors, separate subgroup fits or a new population could yield different results.

## Reproduce

Use a fresh CPython 3.14 environment, tested with 3.14.4. From the checkout or extracted archive root run

```sh
python -m pip install -r studies/telomere/clocks/requirements.txt
python -m unittest tests.test_telo_clocks
python -m studies.telomere.clocks.replay ~/.cache/telobench-clocks --download
python -m studies.telomere.clocks.check ~/.cache/telobench-clocks
```

The replay checks 16 public source files, regenerates all three aggregate reports and compares the offline page. The final command independently checks the original multiplier and the point and optimal gains via least squares. It shares input readers and does not verify resampling intervals. Use a cache outside the checkout and omit `--download` to replay offline. A default-style warning for the supplementary spreadsheet is harmless. Build the deterministic archive with `python -m studies.telomere.clocks.package TeloBench-clocks.zip`.

## Provenance and scope

* [CDC NHANES public methylation biomarkers](https://wwwn.cdc.gov/nchs/nhanes/dnam/), [telomere codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm), [blood count codebooks for 1999](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB25.htm) and [2001](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L25_B.htm), [NCHS public mortality linkage](https://www.cdc.gov/nchs/linked-data/mortality-files/index.html). See [source links and checksums](inputs.json) and [blood count pins](sources.py). We used public derived markers. No restricted methylation sites are required. NCHS substitutes some public follow-up times, potentially affecting the ten-year threshold.
* Li et al., [eLife 2020](https://elifesciences.org/articles/51507), Swedish Adoption/Twin Study of Aging, Supplementary file 2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The subset selection, transforms, forecasts and summaries are our analysis. Earlier twin comparison used this workbook. US EPIC and Swedish 450K measurements involve different platforms, laboratories and processing. We use the published adjustments as given.
* The samples use baseline ages 50 to under 85. The first complete Swedish start and first eligible return at least five years later define each follow-up sample separately. Survival, return visits, missing specimens and variable timing can bias the results. We have no direct test of telomerase activity, polymerase fidelity or cancer prevention. No medical or treatment decisions follow from the forecasts.

In the JSON keys T denotes measured log T/S, C the four clocks, G GrimAge, D the methylation telomere estimate, and B the six inferred cell proportions. Clock indices 0 through 3 represent Horvath, Hannum, PhenoAge and GrimAge respectively. The base predictors are present for every US mortality model. The additional cell adjustment for the assay comparisons omits inferred neutrophils to avoid a sum constraint.
