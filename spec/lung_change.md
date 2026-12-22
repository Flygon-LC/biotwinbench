# Does baseline blood RNA help predict changes in lung function?

**Adding the six genes increased prediction error for both 12-month outcomes.** Among 59 people with idiopathic pulmonary fibrosis, mean forced vital capacity (FVC) fell by 3.00 percentage points of predicted function. Mean diffusing capacity for carbon monoxide (DLCO) fell by 3.56 points. Predicting who would decline and by how much proved difficult. The panel missed FVC change by 5.60 points on average in absolute terms and DLCO change by 5.68 points.

The table shows root mean squared error (RMSE) in percentage points. Lower is better. The last column gives panel minus clinical RMSE and the paired 95% resampling range. Twelve months was primary. The other visits were secondary.

| Visit | Outcome | Pairs | No change | Clinical | Clinical + RNA | Difference [range] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12 months | FVC | 59 | 7.67 | 7.60 | 8.20 | +0.60 [+0.19, +1.12] |
| 12 months | DLCO | 59 | 8.07 | 7.62 | 7.74 | +0.12 [−0.41, +0.78] |
| 4 months | FVC | 69 | 5.99 | 6.10 | 6.28 | +0.18 [−0.10, +0.48] |
| 4 months | DLCO | 69 | 6.70 | 6.47 | 6.81 | +0.34 [+0.07, +0.62] |
| 8 months | FVC | 62 | 7.20 | 7.21 | 7.67 | +0.45 [+0.06, +0.87] |
| 8 months | DLCO | 62 | 7.84 | 7.95 | 8.32 | +0.37 [−0.24, +0.98] |

At 12 months the panel's R² was −0.349 for FVC and −0.142 for DLCO. Both squared errors exceeded the error of predicting the observed mean change, which serves only as the R² reference. The panel beat the zero-change forecast for DLCO but fell short of the clinical model. Neither outcome met the [prespecified criteria](lung_change_plan.md). This check earns no leaderboard points.

## What was tested

The [COMET-IPF series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132607) contains peripheral blood mononuclear cell arrays and lung tests at baseline and follow-up. [Huang and colleagues](https://doi.org/10.1164/rccm.202008-3093OC) studied whether expression **changes** over four months could predict a threshold decline in FVC. Here we used **baseline** expression to predict continuous changes in two measurements. These results do not assess the published classifier.

- We linked exact participant identifiers, using the visit labels in GEO. The 276 arrays cover 75 identifiers. One had no baseline array. Of 74 baselines, one lacked FVC. Of 60 twelve-month arrays, 59 had a complete baseline match. FVC changed in 57 of these 59 pairs and DLCO in 58. We retained the unchanged values.
- At each visit we subtracted baseline from the reported [percent predicted values](https://patents.google.com/patent/WO2020146887A1/en#description), `fvc_pp` and `dlco_pp`. For example, moving from 80 to 72 gives a change of −8 points. We excluded the study's binary decline labels and every follow-up predictor.
- The clinical model used baseline age, recorded sex, the study's smoking flag and both baseline lung tests. The panel added CDKN2A, CDKN1A, LMNB1, SERPINE1, IL6 and GDF15, reusing the [lung tissue panel](lung_transfer.md) in blood. We averaged the 19 matching [GPL15207](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL15207) probes by gene.
- Each person was held out once per eligible visit and outcome. Each fit used only the other participants for predictor centering, scaling and ridge regression, with a fixed penalty of 0.1 on squared slopes in the mean squared error objective. The clinical and panel fits used identical participants.

## Limits

Only 48 people qualified at all three visits. Attrition and missing measurements can change the case mix. The visits overlap, and so do the training sets. The ranges resample paired participant errors 2,000 times with predictions held fixed. They do not include refitting, clustering by center or variation across cohorts. The three visits give correlated evidence.

The submitters report normexp background correction and RMA quantile normalization. That processing preceded our splits and may pool information across participants and visits. A baseline reading also enters the change score with a minus sign, so measurement error can produce apparent regression toward the mean. The public data were available during design. We inspected feasibility before recording the plan and calculated prediction errors afterward.

Bulk blood expression can reflect shifts in cell composition. These six measurements cannot identify senescent cell counts or show why an individual's lung function changed. The disease cohort offers no direct test of normal aging, treatments or whole-body simulation.

## Reproduce

Download the compressed [GEO series matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132607/matrix/GSE132607_series_matrix.txt.gz) as `GSE132607_series_matrix.txt.gz` and the full [platform text](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL15207&targ=self&form=text&view=full) as `GPL15207.txt` outside the checkout. The [builder](../scripts/build_lung_change.py) verifies the compressed matrix and the annotation table including its header, with LF line endings. It skips the platform's changing list of linked samples. The [archive](../evals/lung_change.json) contains only aggregates and probe names.

Run from the checkout using Python 3.11 or newer and the standard library.

```sh
python3 -B scripts/build_lung_change.py /path/to/geo | cmp - evals/lung_change.json
python3 -B -m unittest discover -s tests -p 'test_lung*.py'
```
