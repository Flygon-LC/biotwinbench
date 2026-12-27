# Which end runs short?

[Try the comparison](crossing.html) · [Original results](README.md) · [Tail model](../../../biotwinbench/simulators/telomere_tail.py)

**The sequencing map correctly picked the shorter end of 14 of 16 chromosomes in one imaging study and 12 of 16 in another.** In the second study always choosing p would also get 12. Adding this map to a model with earlier measurements from the sample itself gave little consistent benefit.

These are retrospective tests of published measurements. The investigators had already reported chromosome-specific effects. We built the cross-study tests and comparisons. We wrote the [first plan](TAIL.md) after inspecting the papers, prior results, example values and coverage, then wrote [two-way imaging](IMAGING.md) and [cell line](ORIGIN.md) plans as follow-ups. None was independently registered. The local checksums detect edits to plans. They cannot establish collection timing or blinding. No competition scores changed.

## How much does the comparator matter?

The map combines two sequencing rankings from [Zhou et al., Fig. 1d](https://doi.org/10.1038/s41467-026-78944-5). It uses the same 38 chromosome ends as the [earlier work](TRANSFER.md). We compared the order with published fluorescence microscopy measurements from [Samassekou et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3114248/) and [Wise et al., Table 2](https://doi.org/10.1371/journal.pone.0006013). Their measurement scales differ. All outcomes use relative position within a study. A positive change means lower mean squared percentile error. For example, cutting error from 0.03143 to 0.01637 is a 47.9% reduction. It is not a percentage of correct predictions.

| Target group | Fixed map vs linear anatomy | Fixed map vs quadratic anatomy | Shortest 12 found by map / linear anatomy |
|---|---:|---:|---:|
| Samassekou, 32 healthy adults | +73.9% [55.4, 84.4] | +61.9% [40.8, 75.6] | 8 / 8 |
| Wise, 17 participants, previous test | +32.6% [−24.0, 58.7] | +30.8% [−29.8, 58.1] | 7 / 9 |
| Samassekou, 32 leukemia samples | +39.0% [4.0, 65.6] | +25.9% [−16.7, 58.1] | 7 / 6 |
| One lymphoblastoid line, median intensity | −54.2% [−131.2, 2.9] | −76.3% [−153.0, −14.1] | 6 / 6 |

Only the new healthy group passed all imaging criteria. The fixed map beat its reversal and all 9,999 size-stratified shuffles there. The sample groups are different. Disease, cell type, assay choices and sampling variability can all affect the comparison. The single line in [Supplementary Table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC7343506/) is an extreme stress test. It supplies no estimate of a disease effect. [Imaging results](imaging.json) · [Earlier results](transfer.json)

### Harder comparison, after seeing those results

Can the model still improve when it already knows the ranks from the other imaging study? Withhold both ends of one chromosome together. Train on the other chromosomes' target ranks using p/q, arm size, chromosome size and the other imaging profile. Refit and retune with the sequencing map added. Use nested whole-chromosome folds. These models fill in missing measurements within a study. The fixed map needs no measurements from the target study.

| Target | Map added to linear fit | Map added to quadratic fit |
|---|---:|---:|
| Samassekou healthy | +47.9% [27.4, 63.0] | +40.2% [15.1, 56.2] |
| Wise | −5.0% [−22.5, 7.7] | −20.0% [−61.5, 9.4] |
| Equal weight on the two losses | +20.5% [5.3, 36.1] | +10.2% [−15.9, 31.5] |

**The two-way criterion failed.** Even copying Wise's ranking found 9 of 12 low ends in the new healthy group. The fixed map found 8. Its error reduction versus copying Wise was 31.1% [−39.8, 58.5]. In the reverse direction, copying the Samassekou ranking also beat the fixed map on point error.

The p/q comparison asks a simpler question. Both ends appear on the map for 16 chromosomes. The fixed map selected q as shorter eight times. Those calls matched seven times in Samassekou and four times in Wise. Swapping the map's p and q labels in all 65,536 possible combinations, with the same swaps in both comparisons, yielded a one-sided fraction of 0.00049 for the mean signed cross product of the rank differences. This tests alignment under a label swap assumption. It weights larger differences more and does not test the number of correct calls or the added contribution beyond anatomy. [Two-way results and every pair](bridge.json)

Ranges above resample whole chromosomes with predictions fixed, 5,000 times in the first table and 10,000 in the second. The latter preserves dependence between the two directions. The ranges describe sensitivity to which chromosomes were scored. They omit between-person uncertainty, choice of studies and refitting uncertainty.

## A short end in a single sample

The first quartile (Q25) describes the low end of a distribution. We ask which chromosome ends have relatively low Q25. This is distinct from both the mean and the single shortest telomere in a cell.

[Schmidt et al.](https://doi.org/10.1038/s41467-024-48917-7) supply two kinds of test. In their donor samples, randomly split measurements from each end into two sets of ten. Predict Q25 ranks in one set using the other. Hold out all 100 repetitions of a donor together. In separate tests freeze the fibroblast fit and use full published summaries from the first profile to predict a repeat or five later profiles. No refitting on the latter samples. These checks use the same publication and different sampling depths. Only the last row covers change over time.

| Test | Ends | Carry Q25 | Refit without map | Refit with map | Gain from map, 95% range |
|---|---:|---:|---:|---:|---:|
| Fibroblasts, 8 donors | 31 | 0.04219 | 0.03397 | 0.03343 | +1.58% [0.04, 2.94] |
| Induced pluripotent cells, 6 overlapping donors | 20 | 0.08823 | 0.06271 | 0.06293 | −0.36% [−2.36, 0.87] |
| HG002, two runs on one reference | 38 | 0.00241 | 0.01223 | 0.01304 | −6.63% [−26.51, 10.72] |
| Five later profiles of one cell line | 38 | 0.02314 | 0.02086 | 0.02114 | −1.35% [−10.72, 5.00] |

The two fitted models use ridge regression on the end's mean, median, Q25, standard deviation and interquartile range, expressed as ranks. Only one sees the external sequencing map. We fit penalties by inner donor folds on training data. At least 20 readings per arm in every donor were required for the split tests. Within each test, eligibility uses coverage of all samples. Ranges resample donors in the first two rows and chromosomes in the last two, 10,000 times, holding predictions fixed. The donor fits overlap. These small samples cannot resolve narrow differences reliably.

* On fibroblasts the full fit cut error by 39.9% [30.5, 48.9] against the mean profile of the other donors and 20.8% [18.3, 22.5] against copying Q25. Yet it recovered only 69.2% of the lowest third, versus 68.8% by copying Q25. Giving the model chromosome-end labels shrank the map's incremental gain to −0.02% [−0.14, 0.16].
* Copying Q25 was much better on HG002. The full model had 5.4 times as much error. Shrinkage learned on ten readings can be excessive on well-measured samples.
* At the last time point the full model beat copying by 17.1% [−14.1, 35.7] and the no-map fit by 5.4% [−1.5, 11.1]. Neither range clears zero. Across all five, copying recovered 80% of the lowest third versus 75% for the full fit.

Both criteria for generalization failed. [All comparisons including individual time points](tail.json)

## Following the source cell line across laboratories

[McCaffrey et al., Supplementary Table S1](https://doi.org/10.1101/gr.222422.117) measured IMR90 with optical mapping. We compared the average of three stage rankings to five later profiles of an IMR90 derivative measured in the Schmidt study. This is a comparison of related cell lines in separate experiments. We cannot treat them as one continuous timeline.

On 25 common ends from 19 chromosomes, adding the optical profile to anatomy and three reference profiles cut linear imputation error by 1.2% [−9.7, 10.8]. When both fits knew the first measurement of the same derivative it increased error by 8.3% [1.8, 14.8]. Simply carrying that first rank forward gave error 0.02364, compared with 0.08034 for the optical profile. Requiring ten observations per optical stage left 24 ends and did not change either conclusion. [Every time point and control](origin.json)

None of the studies measures a cancer outcome following telomerase activation, separates DNA copying errors from other risks, or demonstrates that extending telomeres safely changes aging. The most useful next evaluation would freeze the models and test unrelated donors with repeat measurements and later observations in a second lab.

## Reproduce

Follow the [base setup](README.md#replay) with pypdf 7.4.2 as an additional dependency. From the replay root run the following. Repeat without the download flags to work offline. The code checks input hashes, including the normalized cells of the first HTML table in PMC3114248.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_tail
python -m studies.telomere.endmap.imaging ./data --download --check
python -m studies.telomere.endmap.bridge ./data --check
python -m studies.telomere.endmap.tail ./data --download --check
python -m studies.telomere.endmap.origin ./data --download --check
python -m studies.telomere.endmap.crossing --check
```
