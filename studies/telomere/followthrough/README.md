# The family signal

[Interactive comparison](demo.html) · [Simulator](../../../biotwinbench/simulators/telomere_followthrough.py) · [Family results](family.json) · [Calibration](units.json) · [Reference crossover](balance.json)

**A maternal telomere measurement helped estimate a child’s relative telomere length in one direction of transfer. A locally fitted regression did just as well within uncertainty.** The two-way test missed its standard. The separate mitochondrial link failed to improve forecasts consistently. This retrospective analysis adds no leaderboard points.

## One coefficient between two populations

We fit a single slope relating a mother's relative position in her study to the child's position, after adjustment for ages. We estimated this slope in one country and froze it. We used training families in the other country to set units and fit age effects. Test families supplied neither. The new rule estimates an existing measurement in another member of a family. It does not predict the rate of aging.

| Training → test | Pairs tested | Slope used | Gain over ages | Gain over fitting the maternal slope locally | Gain over local quadratic ridge |
|---|---:|---:|---:|---:|---:|
| US → China | 453 | 0.444 | +13.91% [1.60, 20.00] | +0.29% [−9.20, 2.16] | −1.21% [−11.33, 3.18] |
| China → US | 71 | 0.376 | +22.35% [−2.24, 41.29] | +2.92% [−13.42, 16.64] | +7.07% [−13.79, 30.23] |

Each number compares mean squared errors on a normal rank scale. We ranked each reading against training families, used the midpoint for ties and clipped beyond the observed extremes. The US test retained three families previously flagged for unusually discordant results. Excluding them lifted the US gain over ages to 25.48% [2.01, 42.20]. That exclusion depends on the outcome. The 71-family result takes priority.

Pairing mattered in a fixed-fit shuffle of age residuals in both directions (one-sided Monte Carlo p = 0.00025, 3,999 permutations). Matching can also reflect shared environment, handling, or other family effects. The shuffle has a different null from a comparison with a locally fitted model. It does not prove a genetic mechanism. In the US, using both parents locally gave lower average error than the imported maternal rule. In China, using maternal mitochondrial DNA alone gave little help. Neither comparison identifies which parent transmits a trait.

## What broke on the original scale

Fitting the link directly to standardized raw readings and converting back increased squared error over ages in China by **670%**. In the full Chinese supplement the maximum maternal ratio exceeds 160 times its median. We do not know why. We kept every complete family. After seeing the failure we converted rank estimates back with the training median and the middle 50% of measurements. That reduced the influence of extreme values on calibration. Our comparison fits used the same conversion.

| Test | Ages only, MAE | Imported, MAE | Locally fitted maternal, MAE | Gain over ages, MAE | Gain over ages, squared error |
|---|---:|---:|---:|---:|---:|
| China, relative units | 0.2797 | 0.2736 | 0.2737 | +2.19% [0.07, 4.44] | +1.12% [0.58, 13.72] |
| US, base pairs | 799 | 748 | 755 | +6.41% [−5.01, 19.07] | +20.05% [3.77, 35.51] |

MAE means mean absolute error. The secondary squared-error result looks stronger. Absolute error was the repair's primary measure. A simple fixed 0.42 coefficient from the maternal term of a prior [Dutch study](https://doi.org/10.1038/s41598-019-55109-7) gave 0.2734 and 747. This used only the coefficient, without the rest of the Dutch equation. US raw local regression gave 731 base pairs. There is no demonstrated advantage over simple refits.

## How we found the family signal

1. [First plan](PLAN.md) and [three-cohort scores](results.json). From 461 Chinese mothers, we learned a slope for predicting age-adjusted telomere rank from mitochondrial DNA rank. This first reconstruction uses complete batch marginal ranks, including the held-out batch, and needs both distributions. The gain over age was +0.85% [−2.18, 3.79] in 420 German participants and −3.54% [−8.00, 0.51] in 181 Italian participants. Neither beat local regression clearly.
2. [Reference crossover](CROSS.md). The gain in Germany looked much better (+4.90%) after substituting a common B2M reference, and disappeared with a common 36B4 reference (−0.13%). The paper uses separate references. In a balanced diagnostic, sharing either reference reduced apparent error by **1.25% [0.89, 1.70]** in white cells and **5.91% [4.30, 7.80]** in 145 cell-free samples, compared with opposite references. The refitted results were +1.85% and +9.73%. These samples overlap, and the plasma assays had considerable missingness. This exercise changes the measurement definition.
3. [Cross-specimen plan](PAIRS.md) and [results](pairs.json). We hid each of two readings on each side in turn, keeping age, age squared and the other marker from that specimen. Refitting with the matching marker from the other specimen reduced pooled error by 5.91% [2.58, 9.36] in 453 mother and cord pairs, and by −0.19% [−5.86, 4.63] in 143 complete German pairs. The gain in China was concentrated in the two telomere directions. A single slope pooled across markers and moved between studies failed the comparison with refitted controls.
4. [Family plan](FAMILY.md) and [repair plan](UNITS.md). We selected the maternal link after seeing the earlier comparisons. BioTwinBench had also used the US trios for a different family study. These tests reuse both cohorts in opposite directions. The plans document local decisions and do not establish an independent preregistration.

### Why matching references can help

Call the two reference choices A and B. Let t and m denote the age-adjusted telomere and mitochondrial readings, each computed both ways. For a fixed slope b, average squared loss over AA and BB, then over AB and BA. Subtract the matched average from the opposite average. The difference is exactly

    b × (t_A − t_B) × (m_A − m_B)

The code verifies this per person. On the raw log scale each difference equals the same residual reference difference, so a positive slope gets a nonnegative apparent benefit by construction. Ranking removes that guarantee. [The crossover](balance.py) checks both scales and a trimmed sensitivity. This is a warning about interpretation. The actual size of measurement error remains unknown.

### Future outcomes

For a separate outcome test we compared age and sex with richer models for concurrent vascular function in Germany (419 records), and pre-cycle features for later live birth in Italy (181 women, 58 events). Only the Italian endpoint is prospective in time. We used both ages, BMI, smoking, birth and cycle history, FSH with training median imputation and a missingness flag, and antral follicle count. Adding both blood markers, their product and absolute deviation from the transferred relationship changed error versus baseline by +2.55% [−1.06, 6.02] in Germany and −0.59% [−2.39, 1.09] in Italy. Positive numbers signify less error. No consistent advantage appeared over refits using both readings or their quadratic terms. The Italian sensitivity adding methylation age to the baseline also failed to show a gain over that baseline. The data do not establish treatment effects, cancer risk, telomerase activity or polymerase fidelity.

## Reproducibility

The three public spreadsheets and one public archive are fetched only on request, verified by SHA-256 and read locally. All outputs are aggregate. The distribution includes code and results, with no individual records. Source terms apply separately.

* [China, peripartum study and additional file 1](https://doi.org/10.1186/s12884-022-04801-0). Hospital case–control study of 471 deliveries. Maternal blood was obtained around delivery. The two markers used different nuclear references. The case mix limits extrapolation.
* [Germany, cardiovascular study and supplementary table 1](https://doi.org/10.3389/fcvm.2023.1157571). Four leukocyte cycles were complete for 420 of 430. We used the published reference assignments and retained extremes in the main test.
* [Italy, prospective IVF study and S2 file](https://doi.org/10.1371/journal.pone.0261591). Ages 37–39, blood before the cycle, shared reference. The marker distributions differ from those at delivery.
* [US, Zhou et al. and Figure 2 source data](https://doi.org/10.1038/s41467-026-78944-5). Long-read results for 75 trios. We used the 71 with complete ages, approximating parental age at birth by subtracting child age. Children in this cohort differ from newborns, and sample dates can differ.

Use Python 3.14 from the project root or extracted replay folder.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 scikit-learn==1.10.0
python -m unittest tests.test_telo_followthrough
python -B -m studies.telomere.followthrough.replay ~/.cache/telobench-followthrough --download
```

Remove `--download` for a verified offline rerun. [The second solver](audit.py) reconstructs 16 family errors by direct comparisons of ranks and a separate least-squares calculation. It shares the input reader. [The packager](package.py) builds an allowlisted, checksummed zip.

All main estimates use ten repeated five-fold splits. For the downstream outcome fits we tuned penalties by four-fold inner splits using Brier loss or squared error. Intervals in the three-cohort and reference analyses use 4,000 paired participant resamples conditional on fitted predictions. The cross-specimen, family and calibration intervals resample both studies independently and refit with one new five-fold split per draw, keeping duplicates in the same fold (1,200 draws for specimens, 2,000 for family and calibration). These percentile intervals include split variation. They are exploratory, without corrections for sequential selection or multiple comparisons. They do not account for lab, center or population selection. A useful next test would hold the calibration rule fixed in a third family study with a later visit, repeat measurements and ordinary local regression given the same inputs.
