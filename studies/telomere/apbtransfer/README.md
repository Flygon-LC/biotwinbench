# Can two DNA measurements predict a microscopy result?

[Local plan](PLAN.md) · [All scores and resampling ranges](results.json) · [Analysis](evaluate.py) · [Source checks](sources.py)

**The model ranked tumors well but badly underestimated how many would test positive.** A model trained on 36 human cancer cell lines assigned a mean probability of 27.0% to a positive microscopy result. The observed rate was 80.6% in 62 leiomyosarcomas. Using both DNA measurements increased probability error compared with either measurement alone.

The microscopy target was the presence of ALT-associated PML bodies (APBs), sites in cell nuclei where telomeres and PML signals occur together. This is a different question from [predicting a C-circle measurement from content and enzyme activity](../heldpanel/PLAN.md). Here the inputs are C-circle amount and a measure of telomeric DNA abundance. We have no telomerase activity input from these tumors.

## What traveled from cell lines to tumors?

| Inputs | Mean prediction | Brier error (95% range) | AUC (95% range) |
|---|---:|---:|---:|
| Training positive fraction | 30.6% | 0.4070 | 0.500 |
| C-circle amount | 30.7% | 0.3970 (0.2450–0.5780) | 0.885 (0.783–0.965) |
| DNA content | 30.6% | 0.4136 (0.2774–0.5860) | 0.662 (0.444–0.857) |
| Both | 27.0% | 0.4311 (0.2546–0.6223) | 0.903 (0.787–0.971) |

AUC measures how often a positive tumor ranks above a negative one, counting ties as half. Brier error measures squared error of the predicted probability, where smaller is better. Even the best possible constant computed with the true tumor positive rate had an error of 0.1561. That constant uses the answers and serves only as a reference.

| Adding a second measurement to | Brier reduction, % (95% range) | AUC change (95% range) |
|---|---:|---:|
| C-circle amount | −8.58 (−19.19 to +1.40) | +0.018 (−0.058 to +0.065) |
| DNA content | −4.23 (−15.42 to +16.99) | +0.242 (+0.063 to +0.417) |

Both AUC differences were positive. Neither Brier comparison passed the planned requirement of more than 5% improvement and a positive lower bound. The advantage in ranking over C-circle amount alone remains uncertain.

We resampled training lines and test tumors separately with replacement 4,000 times. Each draw kept the two measurements and microscopy result together. We recalculated ranks within each sample, refit all three models and paired their scores on identical test draws. The ranges are the 2.5th and 97.5th percentiles. All draws had both classes in both samples. Only 12 tumors tested negative. The intervals assume independent lines and independent tumors. They cannot capture dependence between related specimens, laboratory differences or selection bias.

## Why the probabilities can shift

* [Wu et al., Table S2](https://doi.org/10.1038/s41467-025-67190-w) report 60 lines with an APB index, whereas the Figure 2F caption describes 59. We used the table's direct imaging calls. The study selected representative lines partly by their C-circle results. Excluding flagged lines, assay references and noncancer lines left 50 with imaging. We used 11 Positive and 25 Negative calls for training. The quadrant reflects signal intensity and frequency.
* [Pérot et al., Table S1](https://doi.org/10.1186/s12885-026-16151-7) report 98 primary untreated French leiomyosarcomas. Only 62 had a recorded tissue microscopy result. They used TERF2 and PML colocalization, with ten or more signals for a positive call and none for a negative call. Fifty tested positive. These criteria differ from the training labels. We excluded unmeasured calls and ignored the composite classifications in columns E and F, which use some of the same information as the predictors.
* The tissue C-circle ratio uses the normalized length measurement as its denominator. Shared measurement error can affect both predictors. A separate imaging endpoint removes the circularity of predicting a classification defined using the inputs. It cannot establish two independent biological mechanisms.
* The linear logistic models use a fixed ridge penalty of one on training-standardized slopes. Each input is first converted to a percentile within its own batch, with average ranks for ties. This uses the other tumors' measurements and removes differences in population levels. A single new tumor in isolation cannot be evaluated this way. No tumor label adjusted a model coefficient, cutoff or intercept.

## Sensitivities

Assigning the 14 Dim or Infrequent cell-line calls to negative yielded a joint Brier error of 0.4911. Assigning them all to positive lowered it to 0.2243, with a gain over C-circle amount alone of only 1.55%. Increasing the reference batch from 62 to all 98 tumors while scoring the same 62 raised the joint error to 0.4971. These are separate checks, each changing one assumption. None cleared both 5% margins.

This retrospective analysis uses published measurements and selected samples. The plan was written locally after related work, before fitting this comparison. It has no external timestamp. The results cannot support a diagnosis, an intervention, or a prediction of future disease or aging.

## Reproduce the aggregate report

Run from the repository root in a Python 3.14 environment. The source loader checks workbook hashes and requires a private cache outside the checkout. It reads the [Pérot workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC13718010.1/12885_2026_16151_MOESM1_ESM.xlsx) and the [pinned Wu supplements](../heldpanel/sources.py). The report contains aggregate results only. Original source terms apply.

```sh
python -m pip install -r studies/telomere/heldpanel/requirements.txt
python -m unittest tests.test_telo_apbtransfer
export OPENBLAS_NUM_THREADS=1
python -m studies.telomere.apbtransfer.replay ~/.cache/telobench-apb --download
python -m studies.telomere.apbtransfer.replay ~/.cache/telobench-apb | cmp - studies/telomere/apbtransfer/results.json
```

The second replay runs offline. Exact comparison assumes the same numerical environment. The tests check tied ranks, separate batch transformations, an independent optimizer, label handling, paired resampling, single-class draws and rejection of untrusted inputs.
