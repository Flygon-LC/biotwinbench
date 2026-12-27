# What did the twin add?

[Open the offline experiment](demo.html) · [Replay](#replay) · [Decisions before scoring](PLAN.md) · [Follow-up checks](AUDIT.md) · [All aggregates](results.json) · [Simulator](../../../biotwinbench/simulators/telomere_readout.py)

**A model that learned separate weights for a person’s two blood draws beat the original twin rule.** The comparison changes two things at once. It removes the twin and lets the model learn how much to trust each visit. With equal time weights, adding the twin actually improved the average prediction by 2.32%. The uncertainty range includes a loss.

We also asked how much to trust a first blood test. The laboratory method separated two groups of studies strikingly well. It added little to a model that already knew how spread out the first measurements were, among other study characteristics. On the same people, the two methods gave much more similar results than the cross-study pattern suggested.

Both main tests missed their criteria. These are retrospective evaluations of later telomere readings. They do not measure an individual's speed of aging, telomerase activity, DNA copying errors, cancer risk or the safety of an intervention. Prior TeloBench analyses used some of these data. The plans have local integrity checks and no independent timestamp. No scores enter the official rankings.

## The family experiment

[Finnicum et al., Table 3](https://doi.org/10.1371/journal.pone.0170765.t003) report two laboratories' measurements on the same blood DNA from Dutch twins. We used the published age- and sex-adjusted correlations only. Their statistical model allowed missing readings, so the entries need not come from one complete-case sample. No private registry records were accessed.

Let r be the same person's cross-laboratory correlation, s the cross-twin cross-laboratory correlation and a the within-laboratory twin correlation. Average both orientations, then give identical and fraternal groups equal weight. The resulting values are 0.5805, 0.4050 and 0.4515. If two readings have unit variance, their average has variance (1+r)/2 and the two twins' averages have covariance (a+s)/2. Assume a fresh reading has covariance r with the person's average and s with the twin's. Solving the two linear equations and scaling the coefficients to sum to one gives **79.97% own and 20.03% twin**. Treating a later visit like a different laboratory is a hypothesis. It can fail even when the original correlations are right.

[Li et al., Supplement 2](https://elifesciences.org/articles/51507) supplied longitudinal observations in the Swedish Adoption/Twin Study of Aging. We used its family codes as published. It has no zygosity labels. The outcome is log blood T/S, a relative measure of telomeric DNA. We used the first two paired visits within one year of age and each member's first measurement more than one year after the later second draw. At least one twin had to return. The 166 forecasts across 100 families had a median gap of 3.0 years from the person's second visit (1.8–10.9). Complete histories and return to clinic select a subset of the original cohort.

All forecasts include age at visit two, sex, the two elapsed intervals and the three wave numbers. The requested forecast time and measurement wave are treated as given. Each family contributes one unit of weight divided among its returning members. We held out each entire family, scaled the predictors anew, and fitted ridge regression with a free intercept and unit penalty on standardized slopes. These comparisons use the same training data. Positive percentages below mean the twin rule reduced mean squared error relative to the named alternative.

| Inputs beyond demographics and timing | Log T/S RMSE | Gain for the original twin rule |
|---|---:|---:|
| Original twin rule | 0.16491 | — |
| Person's two readings averaged | 0.16686 | +2.32% |
| Latest personal reading | 0.15761 | −9.48% |
| Both personal readings with separate coefficients | 0.15851 | −8.24% |
| All four readings averaged equally | 0.16494 | +0.03% |
| All four with separate coefficients | 0.15969 | −6.65% |
| Reverse the twin weights and refit | 0.16802 | +3.67% |

Across 1,000 family resamples repeating all fits, the paired 95% gain interval against separate personal coefficients was **−25.78% to +2.70%**, and against the equal family average it was −5.25% to +6.22%. Dropping wave numbers gave −8.15% against personal history. Of 56 families with returns within a year of one another, the model put the twins in the right order in 32. The simple personal average also got 32 right. A one-sided fair-coin comparison gives 0.175 for 32/56. The fitted predictions share training data, so this reference is descriptive. Predicting the gap gave RMSE 0.198 versus 0.204 for predicting a tie.

### What a substitution test misses

We ordered families by sex and then by the second-visit age of their first returning member in file order. In each evaluation the entire block stayed out of training, including the substitute families. The model refitted after each exchange.

| Whole blocks held out | Substitutions at least as good as real twins | Substitute median MSE | Actual twin MSE | Personal history MSE |
|---|---:|---:|---:|---:|
| 50 pairs of families | 0/500 | 0.02855 | 0.02725 | 0.02527 |
| 17 wider blocks | 15/500 | 0.02829 | 0.02732 | 0.02507 |

In the first check each family had just one possible substitute. Only which member supplied which history could change. In the second, added after scoring, we changed families as well as member orientation using random cycles within blocks of about six. There were 500 distinct assignments. Age differences were 0.4 years at the median and up to 4.7 in the first scheme, versus 1.2 and 7.2 in the second. The counts measure sensitivity to corrupted inputs. They are not permutation p-values for the incremental value of a twin.

There is a simple mathematical reason to keep both controls. Suppose the person's reading already gives the exact forecast. Mixing it with a correlated but noisy duplicate adds error proportional to the variance of the discrepancy. Swapping in an unrelated reading usually makes that error larger. A matching test can favor real pairs even when the added reading contains no new predictive information.

### Can the forecast be repaired?

After seeing the failure we kept the Dutch twin weights but applied them at each visit separately, then learned a separate coefficient for each time. The gain against freely fitted personal history rose to **+1.41% [−2.81, +4.83]**. Restricting both early visits to identical wave numbers left 95 families and a +0.91% estimate. Using only the second blended reading gave +2.58% [−1.92, +7.86] in the main sample. These checks are exploratory.

For a simpler repair, let u be the personal forecast and v the original twin forecast. For any common weight t from 0 to 1, the error of u + t(v−u) is exactly quadratic in t. Average squared error equals mean (u−y)² plus 2t times mean (u−y)(v−u) plus t² times mean (v−u)², using family weights. Even with all answers visible the optimal share was 14.69%, yielding just **0.252%** improvement. The slider in the demo uses these coefficients. This bound covers mixtures of two fixed forecasts only.

In [Ratts and Weng, Figure 5B–C](https://doi.org/10.3389/fimmu.2012.00271), we also tried applying the same weights to paired CD4 and CD8 telomere measurements in six frequent donors. The two cell types have different biology. We used the first two and last shared plotted visits, log kb, separate standardized ridge fits per cell type, and donor-out prediction. The blend gained 4.27% over the own-type average but lost 3.80% against equal mixing. Versus the own-type average, the CD4 gain was −23.33% and the CD8 gain +18.63%. Removing one donor and fitting again gave pooled gains ranging from −21.26% to +7.13%. Chart alignment and ±2 pixel sensitivity are documented in [cells.py](cells.py). Pixel ranges describe chart reading alone.

## The assay experiment

[Bateson et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6599800/) released [18 cohort summaries](https://doi.org/10.5281/zenodo.1240965). We combined the two smoking strata, including between-group variation, and used the pooled Pearson correlations as filed. ESTHER lacks a correlation and has differing denominators. The remaining rows represent 11,980 observations across 17 cohorts. We retained the negative correlation in HAS. Selection by smoking status over time and return to clinic limit interpretation. We use each study's analysis sample size and reported mean interval as known design information. These may depend on who returned.

The four TRF correlations were 0.917–0.971. The 13 qPCR correlations ranged from −0.164 to 0.665. We knew this before fitting. Shared laboratories, protocols, age and selection could explain differences. [Benetos et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3798089/) credit the same investigator with measurements in several related samples. These are not 17 independent laboratory tests. SATSA is represented here too. Neither this comparison nor the cell-type stress test replicates the family study.

We predict the next measurement from its baseline cohort mean m plus b times the initial deviation from m. To allow for noisy readings, we estimate b from other cohorts and bound it between zero and one. In one training study the optimal b is r times SD(later)/SD(first). Mean squared error in units of baseline population variance is (1−r²) times the squared SD ratio, plus the squared difference from the optimal slope, plus the squared mean shift in population SDs. This identity makes it possible to score the forecast without reconstructing individual records. The primary comparison gives each cohort equal weight and refits ridge with penalty 1 on standardized predictors, with the entire test cohort excluded.

| Training information | Mean error |
|---|---:|
| Copy each person's previous reading | 1.41283 |
| Predict the starting population mean | 1.32799 |
| Average slope from all other cohorts | 1.13311 |
| Average slope from other cohorts using the same assay | 1.05344 |
| Regression with age, duration, log sample size, blinding, log starting coefficient of variation | 1.09417 |
| Same regression plus assay | 1.07768 |

Assay improved the simple pooled rule by 7.03% [3.75, 13.00]. Against the refitted regression, the added method gained **1.51% [−2.88, +10.63]**. It helped in 11 cohorts and on average by 16.18% for TRF and 0.28% for qPCR. We resampled cohorts within assay 2,000 times and refitted with all copies of the test cohort excluded. The 1,961 draws containing at least two distinct cohorts of each method give the percentile ranges. Removing one study left gains of 0.31–3.06%. Weighting test losses by participant count gave +1.22%. Leaving out each country label as recorded gave +1.03%. Of 2,380 ways to assign four TRF labels to 17 cohorts, 156 gave at least as much gain. Assignment was observational.

Giving the same-method slope a mean shift estimated in baseline SDs per year from the other same-method studies lowered error to 0.82166. But a common shift across all training studies gave 0.82076 with that same slope. The shift comparison was added after scoring. This average change cannot distinguish aging from batch shifts.

### Both methods on the same blood draws

In [Nettle et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8245883/), [20 men](https://doi.org/10.5281/zenodo.3929510) had both measurements at both visits about 6.6 years apart. TeloBench has used these public data before. The two longitudinal correlations were 0.904 for qPCR and 0.935 for TRF. The correlation between their changes was 0.479. The starting means and spread come from this group, with no later readings used to fit the transferred slopes.

| Method | Slope learned from same-method cohorts | Error reduction vs pooled slope 0.458 | Vs repeating baseline |
|---|---:|---:|---:|
| qPCR | 0.309 | −50.30% [−75.72, −16.26] | −43.01% |
| TRF | 0.942 | +45.28% [+10.05, +63.86] | −0.30% |

These intervals resample the 20 men together across methods 5,000 times with transferred slopes fixed. The best slope with test outcomes visible exceeded the pooled slope for both assays. Shrinking the qPCR slope below the pooled slope therefore could only hurt here. In LSADT, 80 older Danish participants in [Benetos et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3798089/) had a published correlation of 0.91. On standardized position alone, using the other TRF cohorts' mean correlation yielded error 0.174 versus 0.180 for repeating position. This uses follow-up standardization and the rounded published number, transcribed in [assay.py](assay.py). It is a separate diagnostic.

The high baseline agreement in the 20 men suggested a calibration after scoring. Under a common stable trait with independent errors, squared cross-assay correlation equals the product of the two reliabilities and cannot exceed either one. If readings have stable loadings and independent errors over time, this suggests a floor of 0.810 on the slope. With it, qPCR error fell from 0.300 to 0.139. A local leave-one-out regression on the initial reading had error 0.146. For TRF, the floor left error at 0.327 while the local regression achieved 0.177. The model assumptions could fail through shared errors or real changes. This idea needs new paired data.

## Could a changing mixture of cells obscure the reading?

In the [BEE study](https://doi.org/10.1016/j.isci.2026.116546), 32 rows in the [public workbook](https://doi.org/10.6084/m9.figshare.30005287.v1) had positive saliva telomere measurements at all three visits and complete cell estimates at the first two. We treated one row as one person. The paper estimated seven unnamed components from methylation across the study. They are proxies, and this upstream processing limits any prospective interpretation. The largest departure of an estimated total from one was 0.035 before normalization.

Our [separate plan](MIXTURE.md) tests whether a correction learned during pregnancy and early postpartum helps predict log length 36–43 months after delivery. We fitted the initial change in log length on the seven changes in composition. We subtracted half the fitted change from the second reading and added half to the first, preserving the mean. Every forecast included age, gestational age at entry, initial BMI and two early illness counts. Both regressions standardized inputs and refitted from scratch leaving one person out, using penalty 10.

The adjustment reduced squared error by **1.23% [−17.68, +15.76]** against using both readings unadjusted and 32.58% [−28.51, +58.41] against giving the model seven additional free slopes. The simpler average of both readings had lower error than the adjustment at all three penalties (1, 10 and 100). Reversing the correction also did slightly better at penalty 10. In 82 of 499 shuffled assignments of the composition histories the forecast was at least as accurate. The ranges resample rows 1,000 times, repeating both fitting stages and withholding all copies together. The results do not support a specific benefit from these changes.

## Replay

From the extracted archive or checkout root, with CPython 3.14.4 and a new virtual environment, run the following. The download goes to a private directory outside the source tree.

```sh
python -m pip install -r studies/telomere/readout/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_readout tests.test_telo_readout_cells
cache=$(mktemp -d)
python -m studies.telomere.readout.replay "$cache" --fetch
python -m studies.telomere.readout.replay "$cache"
```

In the extracted archive, run `sha256sum -c SHA256SUMS` to check the files. The replay verifies six public source digests, three local decision records, aggregates rounded to eight decimal places and the generated HTML. A successful replay reports three failed scientific tests. Create a new bundle with `python -m studies.telomere.readout.package /tmp/TeloBench-readout.zip`. Only code and summaries are redistributed. The repository license covers project code. Original publications and datasets retain their own terms. No private registry, restricted study or paid model was used.
