# Which copy is longer?

[Interactive comparison](demo.html) · [Measurement model](../../../biotwinbench/simulators/telomere_matched.py) · [Time-series test](../kinetics/README.md)

**Two reports on the same reference cell line predicted which parental copy had the longer telomere at 26 of 28 chromosome ends in a third report.** One disagreement was a tie at the plot resolution. The signal was strong for this reference material. Adding a person’s own benign-tissue pattern to a map of tumor measurements made predictions worse in 20 people.

These are different questions. HG002 lets us test a measurement with the sample and chromosome end held fixed. The tissue comparison asks whether differences between people carry over to another tissue. Neither comparison measures aging over time, cancer risk, copying errors or the effect of changing telomerase. The evidence does not support using the simulator for those claims.

## How the work unfolded

We started with the cross-tissue prediction below. It failed. We checked tissue effects, then used HG002 as a positive control. After comparing two studies we tested distribution shape, then froze the predictions for the third figure. We evaluated additional regressions after seeing the third result. These were local plans without independent timestamps. All source results were public, including prior reports of allele-specific lengths. The contribution here is an auditable prediction and its limits. This study carries no leaderboard points.

## One reference line, three reports

* [Schmidt et al., Fig. 3](https://doi.org/10.1038/s41467-024-48917-7) supply lengths and paternal and maternal labels. We used the public Fig. 3 workbook and kept autosomal p and q arms except 13p, 14p, 15p, 21p and 22p.
* [Sanchez et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11189511/) supply the HG002_AlleleSpecific sheet in the [source workbook archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189511.1/41467_2024_49007_MOESM10_ESM.zip). The authors describe a large difference at 1p. We kept the 35 ends on 21 chromosomes with at least five reads per copy in both studies. Requiring ten left the same ends. Both groups used nanopore sequencing and a phased reference for HG002. Shared mapping biases and overlap in sample preparation cannot be excluded.
* We read the mean markers from [Karimian et al., preprint version 2, Fig. 3b on PDF page 35](https://pmc-oa-opendata.s3.amazonaws.com/PMC10769321.2/PMC10769321.2.pdf). The [published paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12425158/) also discusses these differences. The preprint is the numerical source. The version is pinned, labels transcribed and the dot positions extracted in [third.py](third.py). Seven of the original ends lacked a complete plotted pair, leaving 28 ends on 20 chromosomes. The seven were 2p, 8q, 10p, 11p, 18q, 20p and 20q. We used no other source for missing marks.

We predicted the natural log of paternal mean length divided by maternal mean length. Positive means paternal longer. All errors in this section are root mean squared errors in log units. Each chromosome end has equal weight. For each held-out chromosome, fitted controls exclude all its ends. Inner chromosome folds choose ridge penalties. Weights for the two-paper average were fixed at one half each. No target data were needed to calculate it.

### Predicting the third measurement

[Plan](THIRD.md) · [Digitization and estimates](third.json) · [Post-scoring regressions](compare.json)

| Method | Error |
|---|---:|
| Assume equal copies | 0.3162 |
| Schmidt | 0.1326 |
| Sanchez | **0.1170** |
| Average of both log ratios | 0.1185 |
| Refit a line on the average | 0.1268 |
| Refit ridge on both studies | 0.1310 |
| Add both squares and their product | 0.1647 |

The average reduced squared error by 86.0% against equal copies [47.0%, 98.7%]. Its gain against two-input ridge was 18.1% [−4.2%, 77.4%]. Omitting each chromosome and retraining gave gains of 13.4% to 33.3%. The average increased squared error by 2.6% relative to Sanchez alone. The single-source result and uncertainty make a superiority claim unwarranted.

Changing the vertical position of each mark by up to two pixels in either direction leaves 24 to 28 correct calls. This is a sensitivity check, with the axis and labels held fixed. The largest error was 16q. The average predicted a ratio of 2.06. The plotted value gave 1.16. We kept it. A chromosome-level sign flip gave a one-sided fraction of 0.00000191 for alignment, conditional on exchangeability. With one cell line this cannot estimate performance across people.

### A discrepancy inside the figure

[Panel audit](panels.json) · [Extraction code](third.py)

We retained the original result from panel B. We also checked panel A in the same preprint after scoring. For each violin we located dark horizontal bars, accepting the middle bar only when three were distinct. This yielded 27 complete pairs. We excluded 18p in this check because only two bars were distinct for one copy. The model matched 26 of 27 directions in panel A, with a larger error of 0.1942. This is the same figure and sample, so it adds no independent observations.

The two extractions give opposite directions for 3p and 19p. The 3p difference is close to pixel resolution. The 19p disagreement is substantially larger. Panel B also has a tie at 2q. We cannot resolve the discrepancies here. The predictions agree with both panels for **24 of 27** common pairs. Allowing a worst-case shift of two pixels per mark in each panel leaves **22 of 27**. Neither sensitivity covers transcription, processing or mapping errors. Exact values from the original analysis would be preferable.

### Which information helped?

[Copy plan](COPY.md) · [Errors and specificity checks](copies.json) · [Shape plan](SHAPE.md) · [Shape results](shape.json)

The direct Schmidt ratio agreed with Sanchez on direction at 31 of 35 ends and 29 of 33 after removing chromosome one. Giving the two copies distinct predictions instead of predicting their shared log midpoint reduced squared error by 70.7% [40.6%, 93.8%]. Here each study’s logs are centered on its own other chromosomes, and both predictions use the same source midpoint. The reverse gain was 69.2%. Using medians gave 71.2%.

The ratio forecast reduced squared error by 95.2% against a ridge fit with arm side, pooled length, spread and read counts. Flipping parental labels by chromosome gave a one-sided fraction of 0.00000095. Shuffling ratios between ends within arm side gave 0.0001. Once ridge had the same ratio information its error was 0.0723 versus 0.0758 for direct transfer. The measurement mattered more than the choice of model.

After dividing each copy’s quantiles by its own mean, the matching profile beat swapping at 27 of 35 ends. The shared shrinkage model reduced squared error by just 0.6% [−1.1%, 3.0%] against averaging the two profiles. It lost to every regression. Agreement on the longer copy does not imply we can predict the full shape.

## Matched tissue predictions

[Plan](PLAN.md) · [Mapping check](COUNTS.md) · [Primary results](results.json) · [Follow-up plan](SHIFT.md) · [Tissue and repeat results](shift.json)

The Sanchez source workbook has paired benign and colorectal tumor measurements from 20 people. We joined the existing pairs and required at least five readings per end per tissue. We used 588 matched end pairs with primary chromosome labels. Including alternate labels gave 702. A separate comparison used 216 ends in six paired fibroblast and induced pluripotent samples from Schmidt. We previously studied those donors. The two comparisons differ in tissues, read depths and study design.

Within each sample, subtract the mean log length across eligible ends from each end's log mean length. The result describes the pattern within a sample. The destination values enter scoring only for the held-out pair. Eligibility uses counts from both samples. For each person, learn a destination map on the other people. Our fixed model adds the person’s source deviation from the other people’s source map multiplied by n/(n+10), where n is the read count for that end in the source. Center the predictions over eligible ends. Average squared errors equally within person, then across people.

| Forecast | Colorectal error | Induced pluripotent cell error |
|---|---:|---:|
| Copy the source pattern | 0.2341 | 0.2613 |
| Map from other people | 0.1828 | 0.1187 |
| Map plus fixed correction | 0.1971 | 0.2129 |
| Scale correction using the other study | 0.1826 | 0.1186 |
| Regression with opposite arm and counts | 0.1823 | 0.1193 |
| Add the matching end to regression | 0.1824 | 0.1191 |

The fixed correction increased squared error by 16.3% [9.0%, 25.6%] against the tumor map. It helped 3 of 20 people and lost with medians, greater depth, alternate labels and reversed direction. Shuffling whole source deviations among people on 12 common ends gave a one-sided fraction of 0.1565. In the other comparison the correction helped zero of six people. Learning how strongly to correct on the opposite study nearly removed the effect.

Matching five readings to a disjoint five of the same fibroblast sample reduced error by 26.1% [20.5%, 30.3%] against the map, averaging 100 draws before scoring. That benefit disappeared between cell types. Even the repeat control failed on the colorectal tissues, limiting what we can conclude about their biology. These are splits of existing readings, without independent processing.

The shared change direction agreed in 9 of 20 colorectal pairs and all six fibroblast pairs. Neither passed the planned sign test. In six pairs the smallest possible two-sided-symmetric alignment fraction is 2/64, above the 0.025 criterion. This threshold was unattainable. The pattern from the other study aligned in 14 of 20 and five of six respectively. That exploratory directional result did not rescue the forecasts.

All paired ranges are percentile ranges from 20,000 resamples with predictions fixed, using whole chromosomes for HG002 and whole people for tissue. They exclude refitting uncertainty and selection across exploratory analyses. Omission checks refit models separately. Shared assays, samples and chromosome mapping can produce common error.

## Replay

Run in a clean Python 3.14 environment from the project or extracted bundle. The first run downloads public source files into an external folder. Subsequent runs work offline without the download flag. The code verifies input and plan checksums, refits the comparisons, reads the plot again and checks the interactive demo.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 pypdf==7.4.2
python -m unittest tests.test_telo_matched
python -m studies.telomere.matched.replay ~/.cache/telobench-copies --download
```

The bundle contains aggregate results and derived reference-line ratios. Source records and the original figure stay outside it. Source study terms apply separately. The [chronological comparison](../kinetics/README.md) uses the same Schmidt study, with a different cell line and prediction target.
