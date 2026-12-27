# Good ranking, wrong odds

[Explore the results offline](demo.html) · [Primary plan](PLAN.md) · [Main scores](results.json) · [Follow-up plan](CALIBRATION.md) · [Follow-up scores](calibration.json)

**A fixed rule trained on two childhood cancers ranked C-circle results well in two other cancers. In melanoma, its average probability was three times the observed positive rate.** In a separate comparison, repeat composition carried more predictive information across groups than the amount alone under the original fitting procedure. The gain was uncertain once we gave each model the true average answer. Neither comparison cleared its full set of criteria.

This is a retrospective evaluation of a same-tumor laboratory measurement. C-circles are telomeric DNA rings associated with alternative lengthening of telomeres. [Lee et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6007693/) already studied prediction with the composition and amount of telomeric DNA. Our question is how well fixed predictions transfer and what the simpler alternatives explain. The assays may share DNA material. Neither measures polymerase fidelity, establishes telomerase activity or predicts a future change in health. No ranking points or clinical claims follow.

## Test 1 · Freeze the childhood model

We pooled 117 diagnostic neuroblastomas from [Hartlieb et al., Supplementary Data 3](https://doi.org/10.1038/s41467-021-21247-8) and 63 pediatric high-grade gliomas from [Stundon et al., Supplementary Table S2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10326481/). We retained the sample definitions from the earlier two-way study, including the diagnostic and covariate requirements for neuroblastoma. The glioma group requires a recorded C-circle assay. Labels use the reported test directly. Composite classification might already incorporate a model input.

The [frozen observation model](../../../biotwinbench/simulators/telomere_external.py) is a logistic regression of C-circle status on log2 telomere content in the tumor relative to matched normal tissue. The model uses an intercept of −0.81333 and a slope of 1.39450 in log2 units. The replay checks the stored full-precision coefficients against an independent refit on the two pediatric series. No adjustment uses measurements or labels from the test studies. AUC is the fraction of positive–negative sample pairs placed in the right order with half credit for ties. Brier error averages squared differences between predicted probabilities and binary measurements.

| Destination from Lee Table 2 | Positive | Mean forecast | AUC | Brier | Gain over best constant, 95% range |
|---|---:|---:|---:|---:|---:|
| Pancreatic neuroendocrine tumors (PanNET) | 32/86 (37.2%) | 30.8% | 0.944 | 0.1197 | +48.8% [33.7, 60.5] |
| Melanoma | 11/81 (13.6%) | 40.9% | 0.848 | 0.1697 | −44.6% [−199.8, 12.4] |

The best constant uses the true destination fraction, an advantage unavailable in practice. Against the training fraction, the gains were 48.8% and 2.0%. When fitted on either childhood cancer separately, both rules still beat the best constant in PanNET and lost to it in melanoma. Changing the penalty by a factor of ten in either direction left those signs intact. A hard threshold selected on the childhood cancers gave 0.1163 in PanNET and 0.2716 in melanoma. Neither continuous nor threshold predictions won consistently.

## Test 2 · Hold out an entire cancer type

We now train only on melanoma for PanNET, and only on PanNET for melanoma. Both groups come from the same publication. The profile consists of 19 repeat fractions. The amount is the same log2 ratio as above. Each model gets its own fit and training standardization. We used a logistic ridge penalty of 0.05. The table gives Brier errors and the paired percentage reduction from adding the profile to amount, calculated as 100 times one minus the ratio of the joint error to the amount error.

| Destination | Amount | Profile | Both | Gain over amount, 95% range |
|---|---:|---:|---:|---:|
| PanNET | 0.2560 | 0.1150 | 0.1149 | +55.1% [20.0, 67.6] |
| Melanoma | 0.2358 | 0.1282 | 0.1533 | +35.0% [11.5, 62.9] |

* Adding the profile also improved over amount plus its square, and over amount plus the canonical repeat fraction. Gains over amount were 51.3% and 46.8% with separate training-only five-fold penalty selection.
* Against the profile alone, adding amount changed error by a gain of 0.1% [−5.1, 4.7] in PanNET and a loss of 19.6% [gain range −40.9, −6.6] in melanoma. This fails the planned requirement for both inputs to help.
* Moving intact profiles among tumors in the same fifth of the amount distribution rarely matched the joint model (tails 0.0022 and 0.0002 over 4,999 shuffles). Matching matters. Within-bin differences, assay quality, differences in sample composition or disease subtype could still drive this check.

## Where the apparent advantage shrinks

After seeing both results, we tested the effect of different positive rates. Here the comparison changes to **profile alone against amount alone**. The first row uses no test outcomes for prediction. The next two give each model the destination's true positive rate. They diagnose calibration and cannot be advertised as unseen prediction. The final row uses only the training frequency for prediction and assigns equal scoring weight to positives and negatives.

| Adjustment | PanNET gain, 95% range | Melanoma gain, 95% range |
|---|---:|---:|
| None | +55.1% [21.2, 67.7] | +45.6% [22.5, 70.8] |
| Change prior odds only | +38.1% [−5.9, 59.2] | +38.1% [7.4, 58.6] |
| Fit an intercept to match each destination rate | +28.4% [−22.0, 54.8] | +28.8% [−3.3, 52.7] |
| Score an equal mix | +35.6% [−8.0, 57.5] | +34.5% [11.7, 64.0] |

The unadjusted profile itself still lost to the best constant in melanoma. The AUC gains over amount were 0.001 [−0.087, 0.045] and 0.043 [−0.017, 0.099]. In the unadjusted analysis, replacing a single repeat chosen on training data with the entire profile gave +41.1% [−5.3, 59.7] and +27.6% [−23.1, 58.4]. These data do not resolve whether multiple repeats add information beyond one well-chosen measurement. In particular, only 11 melanoma tumors were positive.

## What is reproducible?

We use the measured C-circle status in [Lee et al., Supplementary Table 2](https://doi.org/10.1093/nar/gky297), excluding their separate predicted calls. Unique sample IDs within each source are checked. We cannot establish independence of people across publications or exclude correlated samples using these tables. For each direction we resampled tumors separately in each dataset 2,000 times, redid the fits including any repeat or cutoff selection, and took the central 95% of paired gains. These ranges condition on the publications. Both directions share data. Multiple studies, subgroup tests and data-informed follow-ups preclude a confirmatory significance claim. We knew published findings and label counts. The plans have local checksums without external timestamps.

Use a new Python 3.14 environment from the project root. In the standalone archive substitute the top-level replay.py for the last path.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_external
python studies/telomere/external/replay.py ~/.cache/telobench-external --download
```

Keep the cache private and outside the checkout. Omit --download for offline replay. Three input hashes pin the public sources. The aggregate archive contains no sample records. Source terms apply separately. The [audit](audit.py) uses the same loaders, a separate optimizer, a rank test and a root solver for the adjusted probabilities. It checks the main regression point estimates. The replay runs the resampling code and compares the saved summaries and generated HTML.
