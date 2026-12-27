# Did the starting telomere assay improve six-month weight forecasts?

**Neither forecast passed.** In 95 rows, adding the starting telomere assay
increased mean squared weight error by 3.71%. The reverse test also lost
slightly. Adding starting weight increased error for the later assay by 0.57%.
Both intervals include a small improvement.

## Which comparison matters?

The weight model already knew starting weight, age, sex code, diabetes duration
and group. The assay model used the starting assay in place of starting weight.
The extra input was the other starting measurement. The table shows root mean
squared error (RMSE) and mean absolute error (MAE) in kg or assay cycles.
Smaller values are better.

| Within-group cross-validation | Weight RMSE | Weight MAE | Assay RMSE | Assay MAE |
| --- | ---: | ---: | ---: | ---: |
| Repeat the starting measurement | 18.344 | 15.686 | 1.1676 | 0.9335 |
| Linear | 6.842 | 5.310 | 0.7877 | 0.6314 |
| Linear with extra input | 6.967 | 5.385 | 0.7900 | 0.6342 |
| Quadratic | 7.609 | 6.222 | 0.7954 | 0.6364 |
| Quadratic with extra input | 7.397 | 6.163 | 0.7949 | 0.6388 |

The linear weight forecast with the assay beat the quadratic model without
it by **16.15%** in mean squared error (MSE). The simpler linear model without
the assay did better still. Adding the assay to the quadratic model reduced
MSE by 5.51%, with a paired 95% interval from −3.84% to +13.75%.
Changing the comparison model changes the apparent benefit.

## What happens when a whole group is missing from training?

The table reports percent reduction in MSE when the extra input is added to
the same linear model. Positive values favor adding it. Brackets give paired
95% intervals. The first row is the main test. The last four rows use the
same three fits, each trained on only two groups.

| Test | Rows | Weight gain | Assay gain |
| --- | ---: | ---: | ---: |
| Within groups | 95 | −3.71 [−9.31, +0.26] | −0.57 [−1.92, +0.78] |
| Group 1 held out | 37 | +0.88 [−8.00, +8.80] | −0.03 [−0.10, +0.03] |
| Group 2 held out | 36 | −17.97 [−29.54, −2.41] | −9.31 [−26.02, +13.57] |
| Group 3 held out | 22 | −9.16 [−15.93, −3.87] | −0.52 [−1.46, +0.79] |
| All three holdouts pooled | 95 | −7.74 [−16.02, +0.13] | −2.72 [−7.81, +2.86] |

The linear weight model without the assay went from 6.84 kg RMSE within
groups to 11.66 kg across groups. We gave an unseen group the average group
representation in the training set. The source describes three interventions
but we retain numeric codes throughout. This tests a change in group mix in a
single study. It cannot establish an effect of treatment.

## How the 95 rows were selected

Kuat Oshakbayev's [Mendeley Data workbook, version 1](https://doi.org/10.17632/pggxcpbs4n.1)
is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The description reports 133 participants in a 26-week study of weight loss
in people with diabetes and hypertension. The workbook contains 107 paired
rows across three groups (37, 36 and 34). We cannot account for the difference.

- We aligned the assay blocks in `3-Gr+` to `n=107` in group and row order.
  The clinical sheet lacks participant identifiers. All 107 reported changes
  in column H match the differences we reconstructed from the two visits.
  This checks consistency of the ordering, without independently confirming
  participant identity.
- We recomputed ΔCt as mean β-globin cycle threshold minus mean telomere
  threshold. Columns D–F and J–L supply baseline readings. G–I and M–O
  supply the follow-up according to the visit headers and workbook arithmetic.
  A conflicting top header says “NTC” above G–I. Two baseline β-globin
  triplets have one missing reading each. The available means reproduce both
  reported ΔCt columns. Interpret the target as the workbook's assay value in
  cycles, without inferring physical telomere length or biological aging.
- Four reported weight differences disagree with starting minus final weight.
  The reported fold changes in the clinical sheet differ from
  `2^(later ΔCt − starting ΔCt)` by more than 0.000001 in 41 rows. We used
  the two weight columns directly and ignored the reported fold changes.
- Six pairs in group 3 share all six follow-up readings. One pair also shares
  all six baseline readings. We excluded both rows in each pair. This uses
  follow-up information to define the sample and changes the mix of groups.
  Keeping all 107 rows, with each pair kept together, gave within-group MSE
  gains of −2.91% for weight and −2.15% for the assay.

## Evaluation and limits

The [local plan](PLAN.md) followed source inspection and preceded fitting.
It has no independent timestamp. Its main test required the linear model
with the extra input to beat both controls on MSE and MAE with a positive
lower interval endpoint for the MSE gain. Neither direction met this rule.
Neither improved against both controls in every group holdout.

We used ten repetitions of five-fold cross-validation, stratified by group.
The main test pooled training rows from all three groups in each fold and
tested on different rows from all three. We refit each model on every split.
Each regression independently chose a
ridge penalty and whether to predict the level or change in four inner folds.
The change model adds the starting value back before scoring. The quadratic
models add squares of continuous variables and pairwise interactions.
We used only training rows for standardization and tuning.

We averaged losses across repeats for each row. The intervals resample
assay clusters within each group 10,000 times, keeping model predictions
paired and fixed. They omit uncertainty from refitting, cohort selection and
data quality. These comparisons have no independent validation cohort.
See the [aggregate results](results.json) for all planned comparisons.

## Reproduce

From the repository root, use Python 3.14 in an isolated environment with
curl installed. The downloader creates a private cache outside the checkout.
The workbook's size and SHA-256 digest are checked before reading.

```sh
python3 -m pip install -r studies/telomere/weightlink/requirements.txt
export OPENBLAS_NUM_THREADS=1
python3 -m studies.telomere.weightlink.evaluate ~/.cache/telobench-weightlink --download --check
python3 -m unittest tests.test_telo_weightlink
```

Omit `--download` to reuse a cached `kz.xlsx`. Omit `--check` to print
the aggregate results. No participant measurements are included here.
