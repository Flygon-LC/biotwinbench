# Does it matter which parent is older?

[Try the offline demo](demo.html) · [Original plan](PLAN.md) · [Unlinked measurements](PAIRING.md) · [Outside comparison](EXTERNAL.md) · [Simulator](../../../biotwinbench/simulators/telomere_paternal.py)

**A difference between parental copies survived every possible overlap allowed by the published lists. A prediction about parental age failed.** In an outside collection even the best single gap, chosen with all the answers visible, could reduce squared error by only 0.0635% relative to predicting equal lengths. This is a limit on one prediction rule in this sample.

We extended the earlier TeloBench family measurement study to separate parental age from shared family history. All work is retrospective. We knew the original findings and had used these collections in other analyses. The plans record successive decisions locally. They have no independent timestamp. This study carries no leaderboard points. It cannot predict aging rates, establish a cause, measure polymerase accuracy or determine whether activating telomerase is safe. No clinical or reproductive guidance follows.

## A forecast from another tissue

[Aston et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3480822/) reported that sperm telomere length increased by an estimated 57 base pairs (bp) per year of donor age across 135 men. They proposed roughly half this value for a child's average length. These are differences across men. Individual changes over time could differ. Their study also reported a leukocyte slope of −19 bp/year. We used both slopes as printed, without fitting them to the family data.

We tested one conditional version of that idea in [Zhou et al., Fig. 2abc](https://doi.org/10.1038/s41467-026-78944-5). Of 75 trios, 71 had all ages. We approximated parental ages at birth by subtracting the child's age from each parent's age. Predict the child's mean blood telomere length in bp. Fit an intercept, child age, each parent's measured blood length and the midpoint of the two parental ages at birth. Add a fixed slope k times half the father's age minus half the mother's age. Refit the other terms in the remaining 70 trios for every prediction.

This fixes the **difference** in parental age coefficients at k. The common trend stays free. An equivalent model adds k times the father's age and refits the midpoint. The proposed k is +28.5. This is a stringent test of portability into a model that already knows parental blood lengths. The original authors did not propose this particular conditional test. The +16 comparison borrows the newborn paternal association in [Factor-Litvak et al.](https://pubmed.ncbi.nlm.nih.gov/26969272/) and provisionally sets the maternal coefficient to zero. We used their point estimate only.

| Model | Root mean squared error (bp) | Mean absolute error (bp) |
|---|---:|---:|
| Ages alone, freely fitted | 1,080 | 804 |
| Parent lengths and child age | 873 | 649 |
| Add midpoint, k = 0 | 864 | 645 |
| Sperm hypothesis, k = 28.5 | 873 | 646 |
| Newborn comparison, k = 16 | 869 | 645 |
| Blood comparison, k = −9.5 | 861 | 646 |
| Parent roles reversed, k = −28.5 | 857 | 646 |
| Both age effects freely fitted | 858 | 662 |

[Full results](results.json). Relative to the midpoint fit, the proposed slope **increased** mean squared error by 2.17% (paired 95% bootstrap range for error reduction −4.67% to +0.35%). Against reversed roles and freely fitted ages, reductions were −3.94% and −3.51%. The point comparison to the midpoint stayed unfavorable after deleting each family and after dropping all three families flagged in the source regression. We kept these three in the main analysis because their discrepancies depend on outcomes. Varying the candidate from 13.87 to 43.13 bp/year using an approximate source uncertainty calculation did not rescue it.

All held-out residuals are affine in k. In this sample, MSE(k) minus MSE(0) is approximately **507.12 k + 2.169 k²**. Every positive fixed slope increased squared error. The fitted optimum of −116.9 is a noisy hindsight result. None of this proves a reversed biological effect. The intervals use 5,000 family resamples, refitting and excluding all copies of each test family. They omit source and study-selection uncertainty.

**The original 1% hurdle was ambitious.** In a post-score design check, the residual variation in half the parental age gap was 1.375 years RMS after accounting for the other regressors. A real effect of 28.5 would correspond to about 39 bp of signal against an estimated residual SD of 808 bp. Under that linear model, the ideal reduction is about 0.23%, computed as signal variance divided by signal plus residual variance. A rough two-sided 5% test at 80% power would require around 3,342 comparable independent families under homoskedasticity. These calculations depend on the population, measurement error and model. They are not evidence for the assumed slope.

## What the unlinked figures can establish

Zhou et al. already described a difference by parental origin. In their Fig. 4c data, one list contains mean lengths for 70 children's paternal-origin copies, another for 68 children's maternal-origin copies. No child keys are supplied. If each list includes at most one value per child from 75 trios, at least 63 children appear in both. Even choosing the shortest 63 paternal means and longest 63 maternal means gives a positive gap. Any larger overlap tightens that lower bound. Pair order within the selected sets cannot change their mean difference. We used no record linkage.

| List or arm class | Difference of list means (bp) | Minimum shared children | Possible mean gap in shared children (bp) |
|---|---:|---:|---:|
| Overall | 448 | 63 | 28.9 to 837.8 |
| Short telomere group | 758 | 58 | 122.3 to 1,390.4 |
| Medium | 480 | 56 | −325.8 to 1,331.1 |
| Long | −7 | 57 | −804.2 to 836.9 |

[Bounds](bounds.json). Fig. 4e groups chromosome arms by telomere length. The short-group list means differ by 758.3 bp in this workbook. The article reports 754 bp. We used the workbook and have no explanation for the small difference. Across children common to all four short and long lists the difference of gaps can have either sign. These are bounds using each panel's margins alone. They concern the listed measurements, with possibly different arms represented on the two sides. They do not address population uncertainty, censoring of individual copies, or the fraction of children with a positive gap.

**Age bins change the question.** The Fig. 4d difference rises by 566 bp between groups below 28 and above 33. The two groups classify each parent by their own age. Suppose age groups use the age differences in Fig. 2. Of 18 children with both parents above 33, only 13 are guaranteed to have both measurements given the counts. In the youngest bin the corresponding minimum is 15 of 18. Comparing children with both parents in the same bin allows a change from −2,141 to +3,177 bp. Even assuming all 18 children in each extreme group have both measurements leaves −575 to +1,686 bp. These possibilities do not dispute the published comparison of separate lists. A summary computed within the same children would answer a different question.

## Can the gap predict another collection?

We used the terminal repeat spans in [Dubocanin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) and [HPRC release 2 documentation](https://github.com/human-pangenomics/hprc_intermediate_assembly/blob/bdc282f9b0c3bcfd41c85b7f09e98a3dd02804ea/data_tables/README.md). In trio-phased assemblies, haplotype 1 is paternal and 2 maternal. We used 110 samples listed as B-lymphocyte with distinct, known family labels, 2,365 paired autosomal ends, and at least ten pairs per sample. These are assembled spans. They can reflect selection and assembly artifacts. They are different from the average measurements in the family study. The external comparison tests an origin gap, with no age data.

Each sample counts equally, then each matched end within it. The paternal span averaged 127 bp longer (95% sample bootstrap range −55 to +306). It was longer at a weighted 49.0% of ends. Including samples lacking family labels gave +157 bp across 126 samples. The 102 Hi-C phased samples with no assigned parental direction gave +133 bp between copies 1 and 2. Their sample mix differs. That comparison cannot isolate technical bias.

| Prediction for the signed gap | RMSE (bp) |
|---|---:|
| Equal copies | 5,059 |
| Constant +448 from Zhou | 5,067 |
| Zhou means by chromosome end | 5,120 |
| Refit one intercept | 5,059 |
| Refit means by chromosome end | 5,084 |
| Refit intercept and slope on Zhou end profile | 5,061 |

[Outside test](outside.json) · [Independent checks](audit.json). The end profile uses differences of mean child lengths by parental origin in Zhou Fig. S4f. Test samples are held out entirely from refits. The fixed 448 prediction increased squared error by 0.34% relative to zero. Even calibrating the external end profile lost 0.082% against a single fitted intercept. It gained 0.92% against separate fitted end means. That weaker control pays a cost for fitting many parameters. The gain drops to 0.74% after centering gaps within samples at evaluation. No model passed.

Refitting inside 2,000 sample bootstrap draws can make high-dimensional controls look worse because duplicate draws reduce training diversity. In the Hi-C check the calibrated gain versus end means is outside its own percentile range. After scoring, we repeated the paired calculation with 5,000 resamples of fixed held-out errors. In the main set the 0.92% comparison then spans −0.50% to +2.36% instead of +0.62% to +4.33%. Neither method captures source uncertainty.

An exact post-score check explains the slider. If the gap is Y, predicting a fixed d instead of zero saves 2d E[Y] − d² in squared error. Even the best hindsight choice d = E[Y] saves only E[Y]² / E[Y²] of the original error. This limit applies to constant predictions only.

## Replay

The summary check verifies selected identities and regenerates the demo in memory. Full reconstruction also verifies input hashes, literally refits the family and outside comparisons, and checks bounds by subset recursion. Use Python 3.14.4 from the checkout or unpacked research bundle. Keep public study files in a private cache outside the checkout. The bundle includes only code, documents and aggregate outputs. No restricted genomes, identity matching, external model calls or paid services are needed.

```sh
python3 -m venv /tmp/telo-replay
. /tmp/telo-replay/bin/activate
python -m pip install -r studies/telomere/paternal/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m studies.telomere.paternal.replay
python -m unittest tests.test_telo_paternal
python -m studies.telomere.paternal.replay "$HOME/.cache/telo-family" --download
```

Omit the download flag for subsequent local replays. [Zhou archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip) · [HPRC manifests](https://github.com/human-pangenomics/hprc_intermediate_assembly/tree/bdc282f9b0c3bcfd41c85b7f09e98a3dd02804ea/data_tables) · [Dubocanin files and methods](https://github.com/StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis). See [input code](external.py) for exact paths. The source publications and their data retain their own terms.
