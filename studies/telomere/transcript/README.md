# What can telomere RNA tell us about aging?

[Open the interactive example](demo.html) · [Prediction plan](PLAN.md) · [Aggregate results](results.json) · [Sample audit](origin.json) · [Age model](late.json)

A model that links telomere DNA to its RNA should predict something beyond the age and source of the samples. We found a striking change in which cells were measured across ages. We also found a separate age association that survived a demanding sensitivity check. **Neither prediction test met its criteria.** This is an exploratory reanalysis of published data. It contributes no leaderboard points.

## Start with the cells

We traced every blood-panel and skin fibroblast entry in [Hsieh et al., Nucleic Acids Research (2025)](https://doi.org/10.1093/nar/gkaf597), [Supplementary Table 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC12242772.1/gkaf597_supplemental_files.zip). TERRA stands for telomeric repeat-containing RNA. The first question was whether the age comparisons in the RNA sequencing panels describe similar cells.

| Assayed material in the blood panel | Under 30 | 30–59 | 60+ |
|---|---:|---:|---:|
| [Sorted T-cell populations](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121827) | 44 | 128 | 0 |
| [Induced pluripotent stem cells](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79636) | 0 | 27 | 23 |

The 172 sorted-cell entries cover **29 participant codes**, ages 24–58, with different T-cell populations and repeat visits. The 50 stem-cell entries have erythroblasts (47) or activated T cells (3) as their reprogramming source. GEO identifies the material assayed as induced pluripotent stem cells. Age describes the donor. All 23 entries aged 60+ in this panel come from that second study. There is no older group against which to test an age contrast within sorted T cells. The iPSC series does contain both adult and older donors.

We used numerical ages and checked the plotted group sizes, since the text labels in the table can disagree with those boundaries. [The source audit](origin.py) checks accessions, ages, source fields and experiment-to-run links against GEO and ENA. [A separate implementation](check.py) reads the spreadsheet XML directly and starts at the sequencing run. Neither procedure identifies people or links a plotted value to an individual accession. This finding concerns the sequencing series. The paper also used a separate blood PCR experiment.

### How much does the source matter?

Figure 5C has 198 recoverable marks for 222 entries. The distinct horizontal positions match the 37 ages. **For any values of the 24 unaccounted readings**, the scatter and counts by age admit two assignments giving **−0.65 and +1.40** for the source-adjusted older minus adult difference. No assumption about their heights is necessary for the reversal.

1. All 23 older entries have visible marks. At each adult age there are enough visible marks to cover every iPSC entry. Thus both examples can assign the same 24 missing readings to sorted cells. This is a possible allocation, not a claim about the true samples.
2. At each age assign the highest visible readings to the required number of adult iPSCs. Their mean is 6.242 versus 5.595 in older iPSCs. The adjusted difference is −0.647.
3. Exchange labels between visible high and low points of the same age. The four largest disjoint swaps take the difference to +0.167. All 15 take it to +1.397. Every pooled statistic of age and reading, including all age-band summaries, is invariant to those swaps. The signs survive ±0.01 variation in each visible reading.

This post hoc [construction](witness.py) uses only marker positions and counts by source and age. It leaves the actual allocation unknown. More information linking sources to individual values could constrain these possibilities. The proof assumes the chart and metadata represent the same entries and that every recovered mark represents a reading at the assigned age.

For the demo's pooled number only, suppose the 24 marks lie underneath printed points of the same age. One completed scatter has Pearson r = 0.314134, matching the reported 0.3141, and a pooled difference of +2.40. We used the first qualifying completion in a seeded search (attempt 723). We did not fit every other statistic in the article. Allowing the labels on the extra marks to vary as well gives −0.647 to +1.406 for that completion. Allowing all missing readings anywhere from 0 to 20 gives bounds of +0.27 to +2.72 pooled and −5.55 to +2.14 adjusted before using the correlation. The signs carry no probability interpretation.

The adjusted coefficient regresses the reading on an older indicator with a separate intercept per source. After subtracting each source's mean indicator, only sources with both age groups contribute. Here this leaves the iPSC comparison. Sorting readings against the residual indicator weights, in both directions within each age, gives the extrema. [The first analysis](totals.json) kept the three table labels separate. The main analysis groups both reprogramming sources together by assayed cell state. See the successive local notes on [totals](TOTALS.md), [overlap](WITNESS.md) and [source](ORIGIN.md). We discovered the source distinction after examining the plots.

## A stronger age association in cultured skin cells

[The fibroblast series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE113957) has 132 distinct cell IDs and 128 recoverable marks in Figure 6C. The unmatched ages are 43, 66, 67 and 84. We used the older band in S8 (37 samples aged 70+) versus 53 aged 30–69, excluding 42 younger samples from this contrast. The caption for Figure 6D uses different language. With every missing reading allowed anywhere from 0 to 80, and every assignment at a tied age allowed, the older minus adult contrast remains **+3.51 to +16.06** after joint adjustment for platform, recorded sex and sampling site. Only strata spanning both bands contribute.

These bounds describe uncertainty in reconstructing the plot. Sampling uncertainty, culture history, selection and other unmeasured differences remain. These are cross-sectional samples from different donors.

### Does the rate change at 75?

The paper suggested late acceleration. We added a linear age model with a slope change at 75 and compared it to a refitted mean, straight line and quadratic. We held out one age at a time, then one entire age decade, refitting every model each time. Every entry gets equal weight. Gain is the percentage reduction in summed squared prediction error.

| Assumptions about four missing readings | Hold out an age | Hold out a decade |
|---|---:|---:|
| Gain over line, full axis | +2.95 to +28.87% | −3.97 to +34.67% |
| Gain over quadratic, full axis | −0.76 to +14.19% | −4.10 to +19.85% |
| Lower bound over line, also require absolute r ≥ 0.365 | +5.73% | +1.69% |

The final condition is necessary if the original correlation rounds to 0.37 and our plotted coordinates are accurate. Relaxing it to 0.36 leaves floors of +5.08% and +0.30%. A quadratic can still win. For the four ages above, hypothetical readings of 1, 70, 78 and 68 give r = 0.3671 and losses of 0.26% and 2.11% versus quadratic. Four readings of 6 give r = 0.3684 and wins of 13.03% and 17.10%. We chose these stress examples after exploring the bounds. Neither set is inferred data. The threshold came from the same series. It needs an independent test.

For verification, each refitted model's error is a quadratic form in the four missing values. The replay checks stationary points on every face of their box. Let y be the centered response and u the centered age vector of unit length. The correlation condition implies C = r_min²‖y‖² − (u·y)² ≤ 0. For candidate fractional gain g, the code checks that (1−g) SSE_control − SSE_model + λC is nonnegative everywhere for a nonnegative λ. Positive slack certifies a conservative floor subject to the condition, up to numerical precision. See the [age plan](AGE.md), [correlation extension](CORRELATION.md) and [implementation](../../../biotwinbench/simulators/telomere_transcript.py).

## Two direct tests of prediction

**In the separate PCR panel**, the 69 symbols in Figure 5G recover the reported correlation between TERRA and the relative telomere DNA ratio (−0.4003). After subtracting both color groups' means the correlation is −0.043. Differences between the two means account for 93.6% of pooled covariance. This percentage describes covariance, not variance explained. The two groups have 27 and 42 symbols. We use the colors because individual ages are unavailable.

Adding RNA reduced leave-one-symbol-out squared error by 14.09% compared to a refitted overall mean. Adding it to refitted age-group means **increased error by 1.72%**. The 95% stratified paired resampling range for gain was −3.95% to +0.01% (5,000 draws with forecasts fixed). The within-color shuffle tail was 0.7222 (9,999 shuffles). Allowing separate slopes lost 4.35%. Rounding both axes to tenths lost 1.74% with a common slope. The two group-specific gains were both negative.

**Across tissues**, we asked whether independent DNA measurements helped locate RNA increases. We matched 35 uniquely labeled autosomal Type I ends to child median lengths from [Zhou et al.](https://doi.org/10.1038/s41467-026-78944-5) and adult age coefficients from [Jain et al.](https://doi.org/10.1038/s41467-026-71172-x). These are population summaries. We made no donor links. Each outcome is the older minus adult fraction of visibly contrasting tiles in S7A or S8A. A tile above the darkest shade in that sample counts as visible. This is a display proxy. Repeated reads or absolute RNA abundance cannot be inferred. Type I visibility rose from 0.53% to 2.75% in blood and 2.09% to 8.82% in fibroblasts. Internal Type III rows also rose, from 0.75% to 1.14% and 0.79% to 2.42%.

For every target chromosome we excluded both arms from training in the other tissue. The baseline included arm side, [arm and chromosome sizes](https://pmc.ncbi.nlm.nih.gov/articles/PMC2695537/), promoter repeats and adult tile visibility. We refitted the baseline and DNA models separately, choosing regularization by inner chromosome holdout. Paired chromosome ranges use 10,000 resamples with fixed forecasts. The shuffle test refits after jointly reassigning DNA inputs within arm side 499 times.

| Target | Gain over fitted baseline | 95% paired range | Shuffle tail |
|---|---:|---:|---:|
| Fibroblasts | +58.48% | +0.78 to +68.23% | 0.104 |
| Blood panel | −0.24% | −0.65 to +0.16% | 0.690 |

The large gain against the fitted baseline is misleading alone. Fibroblast RMSE was 0.126 for the DNA model, 0.196 for the baseline, **0.087 for predicting zero change** and 0.073 for the training mean. Dropping chromosome 8 from the fixed predictions cuts that 58.48% gain to 3.38%. Changing the display threshold reduces it to 14.06% or 8.87%. The reverse comparison failed too. The simulator gets no validated DNA-to-RNA link from this test.

## Replay

Use a clean Python 3.14 environment. From the project root run

```sh
python -m pip install -r studies/telomere/transcript/requirements.txt
python -m unittest tests.test_telo_transcript
python studies/telomere/transcript/replay.py ~/.cache/telobench-transcript --download
python studies/telomere/transcript/check.py ~/.cache/telobench-transcript
```

The download needs about 25 MB outside the checkout. It checks public files against pinned digests. Omit `--download` to repeat offline. The last command uses only the standard library. The replay checks six local plan digests and compares all four saved result files including failed tests. These local notes are retrospective and have no independent timestamp. No participant records, plots from the paper or raw workbooks are included in the replay archive. Public data terms apply separately.

A decisive replication would need both age bands in the same cell population, donor codes to keep repeat samples together, and linked measurements for each sample. A within-person aging claim would also require follow-up. This audit cannot establish telomerase activity, replication accuracy, cancer risk or a safe intervention.
