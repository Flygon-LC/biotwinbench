# Where the telomere map breaks

[Open the offline comparison](demo.html) · [Map results](transfer.json) · [Paired check](paired.json) · [Equal read counts](depth.json) · [Simulator](../../../biotwinbench/simulators/telomere_endmap.py)

**The same chromosome ends tended to run short in different populations. A map built from two studies predicted relative lengths in blood and fibroblasts. Its predictions failed in induced pluripotent stem cells.** The matched comparison is an exploratory lead in six donors. An earlier attempt to use donor-specific information also failed, and the fluorescence result left the cross-technology test unresolved.

The major association was already known. [Karimian et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12425158/) described conserved chromosome-end differences. [Jain et al.](https://doi.org/10.1038/s41467-026-71172-x) and [Zhou et al.](https://doi.org/10.1038/s41467-026-78944-5) compared population rankings. [Schmidt et al.](https://doi.org/10.1038/s41467-024-48917-7) described order conservation between paired samples. Here we quantify the predictive gain over refitted anatomical controls, identify a possible limit of the external map and test whether unequal numbers of readings explain that limit. We knew the source papers. The four local plans were written in sequence. None was independently registered.

## Follow-up on two imaging studies

[Which end runs short?](crossing.html) compares the frozen map with a second set of imaging measurements. It succeeded in the new healthy group. The [two-way refits and short-tail tests](FINDINGS.md) show where the gains disappeared. The original criteria and results below are unchanged.

## What the simulator predicts

Each chromosome has two ends, p and q. A length map gives each end a position from short to long relative to the others. The [transfer plan](TRANSFER.md) fixes this map using the two rankings in Zhou et al. Fig. 1d. Take the 38 autosomal ends available in both, convert each source to midrank percentiles and average with equal weights. The five acrocentric short arms and 18p lack a complete pair of rankings. The map has no fitted target-study parameters.

In each target study, hide both ends of one chromosome together. The observed percentile is the fraction of remaining ends shorter than that end, giving half credit to ties. Fit the linear and quadratic comparisons on the remaining chromosomes alone, using p/q, size of the arm and total chromosome size from [Wise et al., Table 2](https://doi.org/10.1371/journal.pone.0006013). Recalculate training percentiles inside each fit. Select ridge penalties by inner chromosome folds. Score the average squared percentile error over ends. The plotted unit is the chromosome end. No individual blood predictions are available.

| Held-out study profile | Map error | Linear anatomy error | Reduction vs linear, 95% range | Reduction vs quadratic, 95% range |
|---|---:|---:|---:|---:|
| Blood | 0.00981 | 0.07443 | +86.8% [+79.4, +91.8] | +84.3% [+74.3, +90.9] |
| Q-FISH | 0.04357 | 0.06460 | +32.6% [-24.0, +58.7] | +30.8% [-29.8, +58.1] |
| Fibroblasts | 0.05230 | 0.08442 | +38.0% [+10.4, +61.5] | +37.3% [+5.8, +61.9] |
| iPSCs | 0.15298 | 0.08890 | -72.1% [-134.3, -15.5] | -69.5% [-130.9, -13.7] |

Percentages compare squared errors. Positive means less error. The paired 95% ranges resample whole chromosomes 5,000 times with predictions fixed. These describe sensitivity to ends and omit participant uncertainty, tuning uncertainty and repeated exploration. The map found 10 of the shortest 12 ends in blood. In the fluorescence study it found 7 of 12, compared with 9 of 12 for linear anatomy. **The planned test across all three primary studies failed** because the fluorescence ranges crossed zero.

* **Blood.** We transcribed the left-to-right order in [Jain et al., Figure 4a](https://pmc.ncbi.nlm.nih.gov/articles/PMC13195165/#Fig4) from the article PDF, page 7. The 39 labels matched the expected set. Removing 18p gave 38 shared ends and Spearman correlation 0.902 with the Karimian order in Zhou's table, consistent with Jain's reported 0.9. The figure summarizes the PacBio subset of 2,311 people. Available counts vary by arm. We used public figure labels only. GA4K and All of Us share an analysis tool that may contribute to agreement.
* **Fluorescence.** Wise et al. measured lymphocyte samples from 17 people using Q-FISH. The target is the order of the pooled relative measurements in Table 2. The point gain is compatible with a loss under chromosome resampling.
* **Cell types.** Average log arm means across eight fibroblast donors or six induced pluripotent stem cell (iPSC) donors. The latter six also contributed fibroblasts. The inputs are [Schmidt et al., Supplementary Data 4](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM7_ESM.xlsx) and [Data 5](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM8_ESM.xlsx). Keeping only arms with ten reads per contributing donor gives gains over linear anatomy of +42.8% and −43.5% respectively, on different sets of ends.
* **Specificity.** Reversing the map within chromosomes with both ends available raised error in the three primary tests. Against 9,999 assignments shuffled within p/q and size halves, the one-sided fraction including a plus-one correction was 0.0001 in each primary test and 0.2111 in iPSCs. These are conditional diagnostics. Arm labels need not be exchangeable. The absolute gain over a strong control can still be uncertain.
* **More information or a better algorithm?** Adding the map to refitted linear anatomy reduced error by 86.0% in blood, 36.7% in fluorescence and 38.7% in fibroblasts. In iPSCs the reduction was −0.04%. Refitting separate weights on both source maps was competitive. Quadratic regression with both maps slightly beat the fixed average in blood. The information about the matched end is the central result. There is no general advantage of our averaging rule.
* **Post-score sensitivity.** Repeating all fits after removing each donor in turn left gains of 28.7–40.5% in fibroblasts and losses of 43.8–74.5% in iPSCs against linear anatomy. Scoring individual donor profiles, the map won for six of eight fibroblast donors and zero of six iPSC donors. A second implementation using augmented least squares checked every linear anatomy prediction. [Results](robust.json)

## Same donor, same ends, same read count

The [paired plan](PAIRED.md) follows the population results. We required at least 20 reads in each sample of a pair and identical end labels within that pair. The six pairs supplied 25–30 eligible ends each, 163 paired observations in total. Average each donor's Spearman correlations with the external map, giving equal weight to each donor. This comparison uses a different quantity from the population squared errors above.

| Check | Fibroblast correlation | iPSC correlation | Difference |
|---|---:|---:|---:|
| Observed mean lengths | 0.546 | 0.093 | 0.452 |
| Adjust for coverage and anatomy | 0.473 | 0.020 | 0.452 |
| Mean length of 20 randomly selected reads per end | 0.523 | 0.098 | 0.425 |
| Median length of 20 randomly selected reads per end | 0.521 | 0.109 | 0.413 |

All six original differences favored fibroblasts. The paired donor percentile range was 0.318–0.568 using all 46,656 ordered resamples. Two of the 64 within-pair label assignments gave a difference at least as large in absolute value. This is the smallest attainable two-sided fraction (0.03125) under exchangeability. We chose this comparison after seeing the population gap. It is **hypothesis-generating**. Deleting a chromosome gave differences from 0.392 to 0.481. The difference also persisted at 1, 5, 10 and 30 reads, with either external map, and with a common eligible set across donors. The direct correlation between a donor’s two samples averaged 0.383. Some personal ordering can persist even when alignment with a population map is weak.

The [depth audit](DEPTH.md) followed the paired result. Median coverage was 336 reads in fibroblasts and 52 in iPSCs. We checked all 113,208 and 13,205 reported arm-assigned numerical lengths against the counts, means and medians for 352 and 264 sample-arm groups, respectively. We sampled 20 readings per eligible end without replacement, repeating 2,000 times. The central 95% of the resulting gaps was 0.344–0.508 for mean lengths. This range measures only random selection of readings. It adds no independent donors.

Equal counts leave other explanations. Correlations between two ten-read halves averaged 0.778 for fibroblasts and 0.564 for iPSCs. Between-end log lengths also varied less in iPSCs. A crude correction for independent sampling error in raw lengths changed the Pearson correlation gap from 0.392 to 0.385. Systematic assay effects, batch, culture history, correlated reads, clonal selection and different dispersion remain possible. Neither an external mechanism nor a causal effect of cell state follows from these analyses.

## The original negative result

The [first test](PLAN.md) used a balanced panel of 22 ends with 20 or more readings in every sample in all six pairs. Predict an entire centered iPSC log length profile from fibroblast summaries and the other five pairs. Centering the target removes the donor's overall level. All predictors, penalties and profile templates exclude the test donor's outcome. Refitted controls include arm indicators, the other arm's fibroblast reading, depth, training fibroblast profiles and the GA4K reference. The proposed fit adds the matching fibroblast end. See [outputs](results.json).

It reduced squared error by 5.38% versus refitted linear controls (−7.78% to +18.06%) and 10.40% versus quadratic controls (−7.14% to +28.79%). Simply averaging the other five target profiles did slightly better than the proposed fit, by about 0.24%. For correspondence after removing donor and end averages, the whole-profile reassignment fraction was 0.071. **The donor-specific test failed.** Learning agreement with a population map answers a different question.

## What would change the interpretation?

The [standalone scorer](EXTERNAL.md) runs without network access or third-party packages. A second implementation exposed floating-point splitting of mathematically tied ranks. We corrected the consensus by summing integer half-ranks before division. The original average correlation gap moved from 0.45255 to 0.45237. The direction and six paired wins were unchanged.

An outside lab could repeat the matched comparison on previously unseen donor pairs with matched coverage, replicate measurements and separately balanced processing batches. Freeze the 38-end map, eligibility and statistics before receiving results. Require a positive lower donor-level interval in that cohort and consistency across batches and measurement techniques. The [Terai et al. study](https://pubmed.ncbi.nlm.nih.gov/23928219/) was considered, but [its plots](https://mhlw-grants.niph.go.jp/system/files/2013/132011/201306004A/201306004A0004.pdf) do not label individual arms for this comparison.

These outcomes concern relative length profiles. They cannot establish telomerase effects, replication fidelity, cellular immortality, individual aging rates, cancer protection or safety. All results are exploratory and unranked.

## Replay

Run from the research replay root using Python 3.11 or later with NumPy and openpyxl. Keep the data in a local folder. The two source maps are in [Zhou's Source Data, Figure 1d](https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip). The read-count check fetches only two checksum-pinned workbook ranges from [Schmidt's Source Data](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM10_ESM.zip), sheets 5c and 6d. A client without HTTP range support can instead put the unmodified workbooks named `Supplementary  Fig. 5.xlsx` and `Supplementary  Fig. 6.xlsx` (two spaces before Fig.) in the data folder. No sequence files, personal predictions or donor tables are bundled.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_endmap
python -m studies.telomere.endmap.evaluate ./data --check --download
python -m studies.telomere.endmap.transfer ./data --check --download
python -m studies.telomere.endmap.paired ./data --check
python -m studies.telomere.endmap.depth ./data --check --download
python -m studies.telomere.endmap.robust ./data --check
python -m studies.telomere.endmap.verify ./data --check
python -m studies.telomere.endmap.demo --check
```

Drop the download switches for subsequent offline runs. All score comparisons check the generated archive contents. The figure label order is a pinned transcription, so checking those labels against the original still requires a human reader.
