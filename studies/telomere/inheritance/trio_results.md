# Do family measurements transfer between studies?

**A published rule transferred better than an age-only regression. Equal weighting of the two parents was just as competitive.** The three unusual families left out of the original regression explain 37% of the transferred rule's squared error in our broader evaluation.

[Compare samples offline](families.html) · [Scoring plan](TRIOS.md) · [Later checks](ROBUST.md) · [Results](trios.json) · [Analysis](trios.py)

## One outcome per family

We estimated a child's mean blood telomere length in base pairs. [Nersisyan et al.](https://doi.org/10.1038/s41598-019-55109-7) reported five scaled coefficients in a Dutch short-read study with 246 families in the regression. We used row 8 of their [supplementary regression table](https://pmc-oa-opendata.s3.amazonaws.com/PMC6904582.1/41598_2019_55109_MOESM3_ESM.xlsx) for the primary rule. In standardized units the estimate is

    −0.13 × child age
    +0.42 × maternal length + 0.25 × paternal length
    +0.25 × maternal age at birth − 0.08 × paternal age at birth

We approximated age at birth by subtracting the child's published age from each parent's. The original paper describes age at conception. Relative ages, sample timing and the length estimates can differ across studies.

[Zhou et al.](https://doi.org/10.1038/s41467-026-78944-5) published [long-read summaries](https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip) from Genomic Answers for Kids. Figure 2abc gives 75 trios, 71 with complete ages. The authors describe removing three trios where a child's measured length differed markedly from the parents' lengths. Our primary analysis retains them. Those outcomes would be unknown at prediction time. The data do not tell us the source of the discrepancies.

For each test trio we take input and output means and population standard deviations from the other 70 trios. We apply Dutch slopes unchanged, converting predictions to the US measurement scale. This needs other US outcomes to calibrate the units. The refitted controls get those same other families. Both source studies were public before this test. A different table from Zhou had already contributed to the [chromosome-end study](README.md). This comparison is retrospective, with no new blind data.

## Results with all 71 complete-age families

The Dutch rule gave **837 bp** root mean squared error and **640 bp** mean absolute error. Positive gains mean lower mean squared error for the Dutch rule. Ranges are 2.5th and 97.5th percentiles from 2,000 paired family resamples including refitting. Each resampled test family is held out with all copies. The ranges omit uncertainty in the Dutch slopes, the choice of studies and any systematic differences in sample handling. They have no correction for multiple comparisons.

| Alternative | RMSE in bp | Gain over alternative |
|---|---:|---:|
| Age of child and both parents | 1,080 | +39.9% [7.7, 61.9] |
| Ages plus mother’s length | 928 | +18.6% [−4.0, 41.2] |
| Ages plus father’s length | 927 | +18.5% [−7.8, 43.9] |
| Ages plus average length | 848 | +2.5% [−18.0, 23.5] |
| Ordinary regression with all five inputs | 858 | +4.9% [−12.8, 26.5] |
| Ridge regression | 853 | +3.7% [−14.3, 22.4] |
| Quadratic ridge | 962 | +24.3% [−0.8, 63.0] |
| Dutch slopes with parental roles reversed | 851 | +3.2% [−10.9, 16.1] |
| Dutch slopes with parental weights averaged | 834 | −0.8% [−8.2, 5.9] |

Swapping or averaging the maternal and paternal weights applies to both age and length terms. The two ridge fits use a penalty of 0.1 on standardized slopes for mean squared loss. The quadratic model includes squares and all two-way products. Removing one family at a time and repeating the full analysis left the estimated gain over ages between 34.2% and 49.1%. The full refitted regression gained 36.8% over age alone with a wider range [−1.0, 61.2]. The proposed test required lower bounds above zero versus both single parents. **It missed that requirement.** The data also leave open which combination rule is best.

## The three difficult cases

The error in the 68 selected trios was 694 bp for the Dutch rule after recalibrating on that subset. On just the three flagged cases the original 71-family predictions had 2,477 bp RMSE, compared with 2,452 bp for ages alone. This is an outcome-selected group. Its poor results cannot be used to recognize such families in advance. Three of 71 families contributed 37.0% of the sum of squared errors for the Dutch rule.

On the 68-trio technical table in Figure 2de, adding child read length to the **refitted** controls gave 682 bp with the parental average and 691 bp with both parents separately. Child read length requires the child's assay. Using all 75 without age terms gave 916 bp with the two Dutch length terms alone and 912 bp with refitted average parental length.

## Checks added after scoring

The Dutch rule stripped of length terms scored 1,080 bp. Its published child-age-only counterpart scored 1,040 bp. Refitting on ages alone with ridge or quadratic ridge gave 1,071 and 1,087 bp. Replacing both parental lengths together with those of a different family gave 1,216 bp. That number averages squared errors across the five closest age profiles in each training fold, sharing credit for tied neighbors. A regression that averaged separately standardized parent lengths and kept the age terms scored 848 bp.

The useful signal involves family measurements. This design cannot separate inheritance, shared environment or laboratory effects. It does not test telomerase activation, polymerase fidelity, cancer outcomes, treatment safety or aging over time. Future validation needs unrelated cohorts with repeated assays, independent quality checks and eligibility rules set without the child's result. All work here is separate from the leaderboard.

## Replay

Use the dependencies in the [rank comparison](order_results.md). Download mode verifies both public files against pinned digests. Keep input files outside the repository under their original terms. Only aggregate scores are saved.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python -m studies.telomere.inheritance.trios "$data" --download --check
python -m studies.telomere.inheritance.families --check
python -m unittest tests.test_telo_trios
```
