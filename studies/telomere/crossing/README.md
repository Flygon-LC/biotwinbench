# Which signals travel?

[Offline experiment](demo.html) · [First plan](PLAN.md) · [Model](../../../biotwinbench/simulators/telomere_crossing.py) · [Scores and all comparisons](results.json)

**A routine blood panel improved five-year forecasts across two countries. A telomere measurement barely moved the result.** The evidence for the blood panel weakens at older ages in Costa Rica and depends on the model in other US surveys. These are retrospective observations. The model projects one probability from one visit. It cannot simulate an intervention or establish why an individual aged.

## Train in one country, test in the other

Start with age, age squared, sex, age by sex and smoking history. Ask about general health, walking several blocks and climbing stairs. The blood panel comprises C-reactive protein (CRP), creatinine and glucose. Telomere length is represented by the blood telomere to single-copy gene ratio (T/S). Fit each predictor set separately. Use the destination data only for evaluation. The second direction reuses the same two samples.

Values are percent reduction in Brier error, the mean squared difference between five-year death probability and outcome. Brackets give paired 95% resampling intervals. Positive numbers favor the addition. These numbers do not represent a percentage change in mortality.

| Added to a refitted control | Train US → test Costa Rica | Train Costa Rica → test US |
|---|---:|---:|
| T/S after questions and blood | +0.09 [−0.49, +0.74] | +0.03 [−0.39, +0.42] |
| Blood after questions | +3.00 [+0.40, +5.83] | +2.97 [+2.06, +3.88] |
| Questions after blood | +3.31 [−0.29, +6.94] | +4.78 [+3.78, +5.90] |

The US test contained 311 deaths among 2,275 people. The Costa Rican test contained 109 among 573. The unweighted study samples span age 61 to under 85. No participant occurs on both sides of either fit. Prior projects used overlapping cohorts. All three plans are local records, without external registration. [Glei and colleagues](https://doi.org/10.1371/journal.pone.0152486) previously reported limited discrimination by telomeres in these populations. We knew that result. The additional question here is whether a predictor fitted in one country remains useful unchanged in another.

### What survived?

* The blood panel cleared the initial rule. In Costa Rica it reduced error by 4.17% with curved terms and by 3.05% with boosted trees. The original fit beat 998 of 999 age- and sex-matched shuffles of the blood block. With both source and destination resampled, the main gain ranged from +0.33% to +5.96%. Questions helped on average but missed the primary lower bound.
* In Costa Rica the model with blood and questions predicted 18.30% mortality against 19.02% observed. The main gain from blood was 5.16% in men and 0.19% in women. Including ages 85+ in the test with age capped at 85 changed the gain to −0.17% across 796 people. The cap and different case mix limit that comparison. Counting nonperformance of an activity as difficulty gave +3.66% across 627 adults under 85.
* The T/S forecast beat 696 of 999 matched shuffles in Costa Rica. Blood by function terms lost 0.19% against the richer additive fit. Interactions including T/S lost 0.38% against their additive control. Neither T/S nor the explicit interactions met the rule. Complementary measurements can help prediction without demonstrating a biological interaction.

## Two follow-ups with different test records

These were chosen sequentially after earlier results. Neither includes a telomere measurement. The training sample stays fixed at the same 573 Costa Rican adults. No US recalibration. In the plain model, adding all three tests beyond questions reduced error in all four 2003–10 cycles (4,851 people pooled, +2.53% [+1.85, +3.20]). Earlier US-only projects used parts of 2003–08. The dedicated 2009–10 test came first in the decision rule. [Later plan](LATER.md) · [Later results](later.json)

| US destination aged 61–79 | Plain regression | Curved terms | Boosted trees |
|---|---:|---:|---:|
| 2009–10, three labs vs none, 1,362 adults | +1.84% | +0.69% | −2.58% |
| 1988–94, CRP and creatinine vs neither, 3,418 adults | +1.95% | +2.05% | +2.46% |
| 1988–94, both vs strongest single lab | +0.23% | −0.23% | +1.81% |

* **2009–10 failed its robustness rule.** The plain gain was +1.84% [+0.56, +3.08]. The model predicted 13.81% versus 8.74% observed. The boosted result reversed. Against the best single lab the plain gain was +0.68% [−0.34, +0.89]. CRP and creatinine together scored slightly better than all three.
* **1988–94 failed the stricter two-marker rule.** We chose that pair after seeing 2009–10. In NHANES III, both beat neither across three model families. The plain gain over the best single lab was +0.23% [+0.13, +0.33] with 465 deaths. The pair beat all 999 shuffles of either measurement. The richer regression reversed the small gain. The product term's gain against richer regression was +0.14% [−0.06, +0.34]. In the secondary sample including older adults the richer pair improved by 0.91% and the product term by 0.14% [+0.01, +0.27]. Removing the creatinine correction also changed the sign of the richer comparison. Neither sensitivity replaces the primary check. [Earlier plan](EARLIER.md) · [Earlier results](earlier.json)

## Design and limitations

* [US survey files](https://wwwn.cdc.gov/nchs/nhanes/) use [NCHS public linkage](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm) from examination through month 60. These public files can substitute synthetic follow-up times. Costa Rica uses [CRELES wave 2, S3](https://doi.org/10.1371/journal.pone.0152486.s003) from interview. The release flags 280 deaths versus 276 in the paper. Four have rounded exposure of exactly five years. We use DIED5 as released and exclude 24 survivors censored before five years. The exact reason for the discrepancy is uncertain.
* We require positive US exam weights and complete harmonized fields. Current smoking overrides prior smoking. For people unable to walk in Costa Rica or reporting difficulty walking without equipment in the continuous US surveys, both activity limitations count as present. Other nonperformance and unknown responses are omitted in the main analysis. Survey wording, cutoffs and sex coding limit comparability. Higher general health codes indicate poorer self-rated health. [NHANES III](https://wwwn.cdc.gov/nchs/nhanes/Nhanes3/DataFiles.aspx) uses its two direct activity questions. Creatinine follows the [published NHANES III adjustment](https://pmc.ncbi.nlm.nih.gov/articles/PMC3447668/) and CDC cycle corrections in 1999–2000 and 2005–06. The older assay reported CRP at 2.1 mg/L for 58.5% of the primary sample. The later follow-ups use ages 61–79 because newer files cap age at 80.
* Laboratory log transforms use source 1st and 99th percentiles. All tuning and scaling occur inside the source. The rich fit adds squares of log values and age by log value products. Boosting uses 75 trees with depth chosen from 1–3, minimum leaf size 20, learning rate 0.04. Fivefold tuning uses stratified splits. Blood panels are predictive proxies. A forecast can exploit measurement error, underlying disease or differential follow-up.
* We resample 2,000 times, by masked unit within survey cycle and stratum in the US, by participant in Costa Rica. Intervals omit training variation except for the separate 200-refit sensitivity. The best single and pair comparisons reselect the opponent within each resample. No adjustment for multiple comparisons, survey weights or Costa Rican sampling clusters. No inference about treatment, telomerase activity, polymerase fidelity or lifespan extension. No leaderboard changes.

## Reproduce

In a clean Python 3.14 environment from the repository root, run

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 pyreadstat==1.3.9 scikit-learn==1.10.0
python -m unittest tests.test_telo_crossing
python studies/telomere/crossing/replay.py ~/.cache/telobench-crossing --download
```

Use the public data under their source terms. The first run fetches hash-pinned files to a private directory outside the repository. Omit the download flag for offline verification. Keep survey records local. The independent solver reuses the same parsed arrays and selected penalties. It checks 52 logistic Brier errors across the primary and survey-specific samples. It does not independently verify extraction, tuning or uncertainty. The demo is a local HTML file with embedded aggregate results and no network dependency.
