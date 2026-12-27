# Which count explains telomere loss?

[Interactive comparison](demo.html) · [Forecast code](../../../biotwinbench/simulators/telomere_mitotic.py) · [Physical measurements](clocks.json) · [Methylation test](results.json) · [Reproduce](#reproduce)

**A simple passage counter had lower average squared error than a measured population doubling count in three separate local fits.** Early growth helped forecast later telomere change in the study used to develop the growth curve. We could not replicate the benefit across labs.

A passage is a transfer of cells into a new culture. Population doublings summarize the net growth of the culture. They can differ from the number of times any individual cell divided. Each lab may have its own timing and criteria for transfer. Passage can therefore carry information about the lab, and an advantage here cannot establish what causes telomere loss.

These are retrospective, unranked tests in human cell cultures. We used published outcomes, some also used in earlier TeloBench research. The local plan digests detect changes. They do not prove registration or blinding. We report the original failed test and the exploratory work that followed. We made multiple comparisons without a multiplicity correction.

## What a held-out line can tell us

[Comparison plan](CLOCKS.md) · [All directions, first follow-ups and omissions](clocks.json)

First we used the initial telomere reading and asked how much length changed by each later visit, **given** either its passage number or the measured growth. We fitted a separate rate for each method, always excluding the entire test donor. Each series contributes equally within donor and each donor counts once. Positive numbers below mean lower mean squared error (MSE) for the log change than fitting passage alone. Ranges are paired 95% percentiles from 5,000 donor resamples, conditional on the fitted predictions. They can be unstable with so few donors and exclude refitting uncertainty.

| Study | Lines / later readings | Measured growth alone | Measured growth plus passage |
|---|---:|---:|---:|
| Sturm, fibroblasts | 9 / 124 | −17.5% [−73.9, +17.0] | −3.5% [−22.4, +4.7] |
| Lee, disc cells | 14 / 46 | −22.4% [−66.1, +9.9] | −16.4% [−29.0, −1.0] |
| Oja, stromal cells | 6 / 14 | −85.3% [−153.0, −0.7] | −5.1% [−44.9, +47.3] |

The direction of the single-input comparisons held when only the first follow-up counted. Both passage and growth beat predicting zero change on average in each local fit. The Sturm sample includes 13 Control_21 and three Control_3 trajectories. A post-review check with only Control_21 gave −17.4% for measured growth alone.

**Now forecast without the later division count.** We started at the second reading, projected growth at each future passage using early speed and the existing slowing curve, then applied a locally fitted rate. This changes the eligible sample and starting point. It also conditions on the later passage having been observed. The two tasks have different information.

| Study | Lines / later readings | Growth forecast vs passage | Both vs passage |
|---|---:|---:|---:|
| Sturm | 9 / 108 | +25.4% [+8.6, +33.0] | +21.9% [−1.8, +32.6] |
| Lee | 14 / 32 | −2.1% [−30.8, +22.6] | −19.9% [−42.8, −0.9] |
| Oja | 4 / 8 | −68.6% [−87.3, −18.9] | +87.8% [+34.0, +94.0] |

The Sturm growth comparison stayed positive under all single-line removals with refitting and reached +33.5% in Control_21 alone. Its first-follow-up interval crossed zero. In Oja the two-input gain fell to **−27.0%** on one removal and refit. The four-donor result is particularly fragile. The passing rule required improvement in both absolute and squared error, a positive lower interval endpoint and improvement after each omission in all three labs. No method passed.

## How much travels between labs?

[Figure and transfer plan](PASSAGE.md) · [Numerical results](passage.json) · [Figure reader](figure.py)

Using Korean rates in the Oja data, the passage model beat a model supplied with later population doublings on 6 of 6 donor lines. In reverse it won on 13 of 14. These **19 of 20** wins concern the two single-rate estimates with the first observation as anchor. The studies trade roles, so the 20 comparisons share training sets. They are not independent trials. This pattern did not hold for all six transfers when we added Sturm. Growth beat passage for both Sturm to Lee and Lee to Sturm. Different assays and protocols limit interpretation.

| Source → destination | Passage MSE | Known growth MSE | No change MSE |
|---|---:|---:|---:|
| Lee → Oja | 0.03274 | 0.08008 | **0.01655** |
| Oja → Lee | **0.08882** | 0.11643 | 0.19583 |

We digitized 20 markers in [Oja et al., Fig. 5c–d](https://pmc.ncbi.nlm.nih.gov/articles/PMC5763576/#Fig5). The marker finder uses colors, shapes and the passage assignments read from panel d. Some symbols overlap. A second visual reading of panel c agreed within one pixel per coordinate. An independent color check located peaks within three pixels. It could not independently verify every passage assignment. Allowing ±4 pixels on both panel c coordinates, with fixed axes and passage assignments, yields conservative MSE ranges of 0.0296–0.0361 for passage and 0.0678–0.0937 for growth on Oja. In reverse they are 0.0828–0.0951 and 0.1036–0.1282. These ranges cover graph reading only, exclude assay and sampling uncertainty, and do not certify every individual win. Repeating the central readings in kilobases and restricting each study to the first follow-up preserved the average direction.

## What the simulator learned

1. **Separate assay test.** [Original plan](PLAN.md) · [Results](results.json). We fitted a change in median PMD solo-WCGW methylation per population doubling on six Sturm lines and ten control series. We then forecast growth and methylation at 141 later readings in 16 Endicott subcultures from seven other lines. This is a DNA methylation outcome. No telomere measurement is implied. The two datasets appear together in the Endicott paper. From the first two visits we projected initial speed v for h more days with remaining capacity R = max(5, 60 − current doublings). Predicted growth is R × (1 − exp(−vh/R)). The collection day is known and may itself signal growth.
2. **Original test failed.** Growth MSE was 58.34 against 101.39 for constant speed, 370.17 for source ridge and 11.76 for a ridge regression trained on other destination lines. Methylation MSE was 0.002160, a 55.4% reduction against source ridge [+3.7, +71.3], but the gain over elapsed days was uncertain [+29.7%, interval −33.8 to +58.0]. Local ridge achieved 0.001885. Both primary outcomes failed the full criteria.
3. **Timing and specificity.** [Same-day plan](MATCH.md) · [Results](match.json). At 33 matched donor-days, 69 pairs from five lines shared the same two early dates. The simulator raised MSE for the difference in methylation changes by 5.8% versus zero difference. Supplying later growth reduced MSE by 7.0% [+0.2, +15.3]. On the difference in final levels this shrank to +1.5% [−34.5, +23.1]. The separate condition comparisons involve only one and three lines.
4. **Improvement and failure.** [Shape](SHAPE.md) · [Growth estimates](shape.json) · [Matched controls](RELAY.md) · [Results](relay.json). We replaced the fixed growth curve with a local, donor-held-out ridge trained on growth, then multiplied by the other lab's methylation rate. This uses extra training labels. MSE fell to 0.001370. That beats full local regression by 27.3% [−10.2, +50.1] but **loses by 12.9%** to direct prediction using the exact same five inputs and penalty chosen for growth (0.001213). Reversing direction also failed the full comparison. The two rates were close (−0.004150 and −0.004165 per doubling), which does not guarantee a useful forecast. Physical telomere tests on Sturm and Lee also failed the full comparison.
5. **Can a rate change rescue it?** [Linear bounds](LIMIT.md) · [Results](limit.json). Even with the answers, any fixed combination of those two growth forecasts plus an intercept has MSE at least 0.0012658 in the seven-line Endicott panel. The matched control did better. Only two of seven omissions retained this ordering. In the separate Korean test starting at passage 3, any common slope and intercept on **measured** additional doublings give MSE at least 0.0185175. A fitted initial speed × elapsed days control achieved 0.01672 and retained its advantage in 13 of 14 omissions. These mathematical limits concern the given inputs and outcomes. More flexible models can fall outside them. [Monotone bounds](BOUND.md) and [shape bounds](SHAPE.md) were inconclusive for broader growth laws ([bounds](bound.json), [shapes](shape.json)).
6. **Data checks.** The 128 shared assay rows joined by two identifiers. Recorded times and doublings disagree by up to 8.2 days and 10.7 doublings. The archive includes alternate and strict-subset checks. The 97 Korean post-passage-3 counts included 32 paired outcomes. A US-fitted multiplier of 0.497 on early speed cut division MSE from 42.10 to 10.72 for the paired subset. The telomere ranking depends on which early reading anchors the forecast. In the Czech table, the true division pairing had MSE 0.12958 compared with 0.11305 on average across all 3,628,800 reassignments. See the additional checks in [results.json](results.json).

The next informative test would use a separate dated series with measurements made on a fixed schedule, independently recorded growth and direct physical telomere measurements. Keep missed visits in the evaluation. Compare a blinded forecast with a lab-specific passage model and refit the same model without growth. These results cannot support claims about clinical aging, telomerase treatment or cancer risk.

## Reproduce

Open [demo.html](demo.html) offline. From the checkout or the extracted kit root, use Python 3.14 on Linux. The first check compares local plan hashes, scores shared across reports and the rendered demo. The last command fetches six pinned public files (about 4.75 MB) outside the project, rebuilds all eight reports and checks 80 quantities with a separate least-squares implementation. Omit the download option to reuse a verified cache. Only software, documentation and aggregate results are packaged.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/mitotic/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_mitotic
python -m studies.telomere.mitotic.replay
python -m studies.telomere.mitotic.replay "$HOME/.cache/telobench-mitotic" --download
```

## Public sources

[Endicott et al.](https://doi.org/10.1038/s41467-022-34268-8) provide the methylation workbook. The comparison uses the [Sturm et al. Cellular Lifespan Study](https://doi.org/10.6084/m9.figshare.18441998.v2) for quantitative PCR ratios, [Lee et al.](https://doi.org/10.1371/journal.pone.0144177) and [Oja et al.](https://doi.org/10.1186/s13287-017-0740-x) for telomere length in kilobases, and [Pilbauerova et al.](https://doi.org/10.3390/biom11030464) for the secondary pairing check. The code license is separate from each source's terms.
