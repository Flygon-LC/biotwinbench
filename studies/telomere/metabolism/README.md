# Can a forecast win by standing still?

[Open the interactive audit](demo.html) · [Original protocol](https://github.com/Flygon-LC/biotwinbench/blob/main/spec/transfer_plan.md) · [Blood study plan](PLAN.md)

**On the masked follow-up questions, estimating the missing starting reading and repeating it beat all six archived programs.** The result depends on one physical panel. A regression fitted to follow-up data did better still, but almost all its gain over the local fit could be reproduced by adding just one average change per outcome and horizon to the static estimate.

This is a retrospective test of a scoring method. We chose the comparison after seeing the original results. The six programs were written for the broader benchmark, which includes complete histories and two molecular tests. Neither the official scores nor their order change. No model was called again.

## The experiment in one person

Imagine a person whose grip readings are hidden. We know their lean and fat mass. We estimate their grip at the last early visit from those measurements and submit the **same grip** for both later visits. This estimate can score well even if we know nothing about how that person changes. A second version adds the average change seen in training, the same adjustment for everyone. Only the third version can learn different changes from different histories.

| Masked follow-up only | Points out of 100 |
|---|---:|
| Local regression, reduced to a mean when history is hidden | 50.568 |
| Six archived entries | 52.624–52.915 |
| Estimate trained on one early snapshot only | 54.684 |
| Static estimate trained on available early histories | 55.463 |
| Static estimate plus the training group’s average change | 56.116 |
| Joint regression fitted to actual future measurements | 56.209 |

The static model beat the highest entry by **2.55 points** with a paired 95% range of **1.71 to 3.37**. We took the highest of the six again on every draw. Even the first-snapshot variant led by 1.77 [0.76, 2.74]. It learns its coefficients from just the first visit but retains the original population calibration. Joint regression beat static by 0.75 [0.24, 1.21]. Adding average change recovered **98.3% of the joint gain over local** using (56.116 − 50.568) / (56.209 − 50.568). This is a descriptive ratio of point differences. It says nothing about the fraction of human aging predicted.

The remaining joint advantage was **0.094 [−0.089, 0.275]**. Removing the test group’s average error separately for each method left 0.097 [−0.098, 0.292]. With earlier readings visible, joint regression scored 54.148 versus 54.279 for a separately fitted local regression, a gap of −0.131 [−0.485, 0.210]. Neither comparison passed the [stability requirements](DRIFT.md). Small effects remain possible.

### Why the result can reverse

| Held-out panel | Records | Static | Joint | Static minus best entry, 95% range |
|---|---:|---:|---:|---:|
| Trajectory, California grip and body composition | 161 | 68.47 | 70.15 | +11.41 [9.45, 13.23] |
| Mobility, Kosovo to California | 328 | 51.67 | 52.30 | −1.22 [−2.21, −0.29] |
| Systems, Mayo to Stanford | 55 | 46.69 | 46.94 | −3.59 [−5.83, −1.47] |
| Vitals, hospital A to B | 606 | 50.54 | 50.55 | +0.04 [−0.35, 0.43] |
| All except Trajectory | 989 | 49.55 | 49.87 | −1.65 [−2.50, −0.78] |

The large Trajectory scores come from grip (76.18) and lean mass (78.20), with little from fat mass (51.04). Giving an exploratory fit only initial age, sex and height, fields unavailable to entrants, scored 1.93 [0.10, 3.76] points above static in this panel. Adding those fields to the other measurements gained 3.84 [2.92, 4.77] over static. With full histories they added 0.79 [0.03, 1.59] to the local fit. Stable differences between participants can be informative even when change is difficult to predict.

### Checks that make this comparison interpretable

- [Archive](ARCHIVE.md) and [aggregate estimates](archive.json). We replayed all ten scored entries and controls with the original engine. This separate comparison uses only the four longitudinal panels in the ratio 25/20/20/15, renormalized after any deletion. The original protocol weighted masked forecasts at 25% of these panels, or 20% of Overall. The molecular tests compare samples at one time and are excluded from this analysis.
- Points per target are 100 × B / (B + L), with reference MSE B and method MSE L. The reference is the latest reading, or standardized zero if hidden. A tie gets 50. The static model uses only the early block of the training moment matrix. All target history is removed from predictors, with an unpenalized intercept and 0.1 ridge penalty on slopes. The common change is estimated on the development population only. The code confirms that adding a regression on centered changes reconstructs the joint equation numerically.
- [Paired replay](PAIRED.md) and [results](paired.json). We checked every test moment against the original archive and reconstructed full and masked scores from 1,150 records. California panels are disjoint. Within each panel 10,000 bootstrap draws keep outcomes and models for each person together, recalculating reference denominators. [Drift results](drift.json) include every omission, outcome and centered comparison. Centering is an evaluation diagnostic that needs test outcomes.
- The archive selects complete follow-ups. Within each study pooled early readings, including the hidden channel, set population means and scales. No individual hidden value enters the predictor directly. This is batch calibration and simulated missingness. Intervals are conditional on fitted models, calibration and selected panels. They omit retraining, panel selection, multiple testing and population shift.

## What happened to TeloBench?

The original question was whether metabolic measurements help forecast the next relative telomere reading. We trained on 664 Costa Rican participants outside Nicoya and froze the fits. We evaluated 151 other participants in Nicoya at 18–30 months and a separate Ukrainian sample of 29 at three months. The latter was a dietary study in people with prediabetes. Time, population and assay context differ substantially. The groups are too small to rule out subtle effects.

| Added measurement → target, earlier target available | Nicoya, MSE reduction | Ukraine, MSE reduction |
|---|---:|---:|
| Blood sugar and lipids → relative telomere length | +0.17% [−0.92, 1.24] | −0.99% [−3.73, 2.13] |
| Relative telomere length → metabolic panel | −0.82% | −1.40% |
| One lipid measure → the other | +2.09% | −0.35% |
| One blood pressure reading → the other | −0.42% | +1.14% |
| Lipids → glycated hemoglobin | +0.08% | +1.01% |

The lipid pair is triglycerides and total cholesterol divided by HDL. The pressure pair is systolic and diastolic pressure. Each comparison uses refitted age and sex controls with the target’s previous level when visible. The reverse check also retains the other metabolic inputs. We used development-only fivefold penalty selection and baseline population calibration. [All results](results.json) include quadratic fits, other-person substitutions, alternatives selected in hindsight, all-input controls, individual deletions and paired intervals. No link passed the full-history standard. No restricted link established superiority over the all-input controls.

When the target’s previous level was **hidden**, lipids reduced error by 17.2% and 19.5%, and pressure by 23.5% and 30.2%. These passed the masked information checks. We then separated starting-level recovery from temporal information. For starting value x, later reading y and forecasts a and b, the reduction in squared error equals

    (y − a)² − (y − b)² = (x − a)² − (x − b)² + 2(y − x)(b − a)

The last term was negative for both links in both populations. For blood results we divide both terms by mean later error of the base forecast. For archived points we multiply each mean term by 100B / [(B + L₀)(B + L₁)]. These terms add exactly. They are an accounting identity and cannot identify causal effects.

[Follow-up plan](CARRY.md) and [results](carry.json). Removing demographics and using three common blood tests let us evaluate 56 Stanford participants over three later visits. The same initial inputs reduced masked lipid errors by 22.8–27.7%. With prior levels, changes ranged from −1.8% to +1.1%. None of the three reduced-panel requirements passed across all five evaluations. The Stanford selections may overlap between studies. No Stanford telomere outcomes were used.

These tests concern measured proxies. They cannot establish telomerase activity, error rates in DNA copying, cancer risk, or what would happen under an intervention. They provide a practical requirement for future simulator studies. Beat a refitted estimate of current state plus group change, show gains when the earlier value is available, and repeat the test on an independent population.

## Reproduce

The five plan files record the sequence of local decisions and are checked by digest. They were not independently registered. The [demo](demo.html) reads no external files at runtime. In the standalone ZIP use the root replay instructions. In a repository checkout run the following with Python 3.11+, NumPy, pandas, xlrd and openpyxl. Keep source files outside the checkout in a private directory.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
D="$HOME/.cache/biotwinbench/telo-replay"
python -m studies.telomere.metabolism.offline
python -m studies.telomere.metabolism.evaluate "$D" --check --download
python -m studies.telomere.metabolism.carry "$D" --check --download
python -m studies.telomere.metabolism.paired "$D" --check --download
python -m studies.telomere.metabolism.drift "$D" --check
python -m studies.telomere.metabolism.demo --check
python -m unittest tests.test_telo_metabolism
```

The first command after setup verifies forecast points from aggregate matrices with NumPy alone. The paired command downloads 2,000 files from hospital B as well as the California workbook and Stanford tables. It checks test records against the archive and uses stored development moments, with the California development sample also rebuilt. Omit download flags for offline repeats. The original Stanford portal uses HTTP, so the program checks pinned bytes before parsing. Further use of input tables is subject to each provider’s terms.

## Data credits

- [Rosero-Bixby et al., CRELES](https://doi.org/10.1371/journal.pone.0223766), [supplement](https://doi.org/10.1371/journal.pone.0223766.s001). Paired positive measurements, lab-adjusted metabolic fields and regional split.
- [Khalangot et al.](https://doi.org/10.1002/edm2.70210), [supplementary workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC13580824.1/EDM2-9-e70210-s001.xls). Positive paired measurements including relative telomere length in blood mononuclear cells.
- [Stanford iPOP](https://med.stanford.edu/ipop/data-download.html), [Zhou et al.](https://doi.org/10.1038/s41586-019-1236-x). Shared visit windows and selected lab fields. [Mayo sequential study](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/pbcseq.html) for the original development moments.
- Arindam RoyChoudhury (2019), [Rancho Bernardo data, version 4](https://data.mendeley.com/datasets/pfxd9j49xg/4), and Krasniqi, Boshnjaku and Wessner (2024), [Kosovo data, version 1](https://data.mendeley.com/datasets/jcfjfh8ybk/1). Selected visits and participants, log times and converted mass units.
- Reyna, Josef, Jeter, Shashikumar, Moody, Westover, Sharma, Nemati and Clifford (2019), [PhysioNet Challenge 2019](https://doi.org/10.13026/v64v-d857), version 1.0.0. Selected samples and six-hour averages. [Reyna et al.](https://doi.org/10.1097/CCM.0000000000004145).
- Robinson et al. (2021), [proofreading variants](https://doi.org/10.1038/s41588-021-00930-y), within-donor contrasts included only for verifying the original score. The California, Kosovo, PhysioNet and crypt sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
