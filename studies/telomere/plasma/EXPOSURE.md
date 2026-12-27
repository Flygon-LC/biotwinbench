# Blood telomere transfer across cohorts

Retrospective design fixed before scoring, after seeing the paper, the spreadsheet layout, missingness and aggregate telomere summaries in both cohorts. No blind or causal claim. The baseline and outcome are whole-blood qPCR mean kb per chromosome end. Do age and sex modify how the starting reading predicts the later reading in a separate group?

Use all 100 discovery participants in File S1, first and last measurements. Ignore the middle visit, responder status and the discrepant day labels. Use only the paper's first standard exposure contrast in File S2 for the primary test, combining the first pair in Revaccination (16) and last pair in Single Dose (13). Stress tests use the last pair in High Dose (13) and the first pair in Placebo and Single Dose (18). The last 13 also contribute to the primary test. Do not pool rows across contrasts.

Forecast later level in kb. Compare persistence, adding the discovery mean change, discovery-only ridge on starting level, ridge on level plus age and sex, and the same ridge with two additional products of centered starting level with centered age and sex. Encode female as 1. Standardize each design column in discovery only with population SD, replace zero SD by 1. Fit with unpenalized intercept and penalty 5 on the sum-of-squares scale for all standardized slopes. No validation tuning.

Primary statistic is percent MSE reduction of the interaction fit against the matched additive ridge in the first standard group. Report against all other controls too. Check mean signed error (prediction minus observation), RMSE, and percent reduction in centered error variance, centering only for scoring. Check specificity as primary minus placebo gain against additive ridge in percentage points. Resample people within discovery and each validation arm with replacement 2,000 times using NumPy default_rng seed 12341624. Preserve the same draws for shared participants, refit all regressions and transformations for every draw. Report paired percentile 95% intervals. A transferable, exposure-specific gain would require positive lower bounds in primary absolute and centered comparisons against every control, and on both specificity contrasts. Other contrasts descriptive. This cannot establish an exposure effect or a biological mechanism.

## Results

**The age and sex interactions did not pass the transfer test.** In the 29-person
primary comparison, they reduced squared error by 3.21% relative to refitting
without interactions. The paired 95% interval went from a loss of 16.94% to
a gain of 15.58%. After removing each model’s average error, the gain was 0.44%
[−24.91%, +10.81%]. The interaction fit overpredicted the later reading
by 0.88 kb on average [0.14, 1.58]. Adding the discovery group’s average change
to the initial measurement was more accurate here.

| Later reading RMSE in kb | First standard | High | Placebo |
| --- | ---: | ---: | ---: |
| Repeat earlier reading | 1.602 | 3.265 | 1.222 |
| Add mean change | 1.395 | 2.638 | 1.451 |
| Earlier reading ridge | 1.540 | 3.238 | 1.314 |
| Add age and sex | 1.602 | 3.434 | 1.497 |
| Add both interactions | 1.576 | 3.418 | 1.508 |

Against the additive model the interaction gain was 4.69 percentage points larger
in the standard group than in the placebo observations [−26.44, +44.00].
The centered contrast was 12.58 points [−36.61, +88.05]. Neither establishes
specificity. In the high group the interaction fit overpredicted by 3.10 kb
[2.00, 4.18]. Centering removes this bias from the metric, so centered results
alone would obscure a substantial transfer failure.

## Sources and limits

[Bulut et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12341624/) report both
cohorts. Both workbooks give mean telomere length per chromosome end in whole
blood, in kb. These are bulk DNA measurements. Changes in the mix of cells,
measurement variation and regression to the mean could contribute. They cannot
identify individual cells’ telomere dynamics, telomerase activity or aging rate.

* [Discovery workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC12341624.1/mmc2.xlsx)
  has headers d0, d90, d180. The methods, Figure 2 and
  [Figure S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC12341624.1/mmc1.pdf)
  give a different schedule. We assume column order and make no claim about exact
  elapsed time. The paper and supplement also differ on sex counts among classified
  participants. Selection partly depended on later response. Omitting the status
  field prevents direct leakage but cannot undo that selection.
* [Validation workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC12341624.1/mmc3.xlsx)
  supplies 47 people from a later study at the same center. Different recruitment
  windows and eligibility exclusions support participant separation. Workbook
  codes are disjoint but cannot prove identity across files. Figure 4F defines the
  pooled first standard comparison. The cohorts differ in participant selection
  and exposure preparation. These are separate groups within one paper.
* In a post-scoring audit, the specified standard pairs yielded an 8.90% mean
  proportional decline, or 10.25% using the ratio of group means. Neither reproduced
  the article’s 31.7% summary. The discrepancy is unresolved. We retained all
  eligible measurements and the original test. Treat this as a sensitivity analysis
  of the published worksheets. Sampling intervals cannot cover these source
  uncertainties, and the intervals have no multiplicity adjustment.

## Reproduce

Place the two linked workbooks in a local directory under their original names.
From this directory, use Python with NumPy and openpyxl. Only summary results
are returned. Each metric triple gives the estimate and the lower and upper
percentile limits. Gain columns compare the interaction fit with the named
control using 100 × (1 − interaction error / control error). Absolute comparisons
use mean squared error. Centered comparisons use the variance of prediction
errors. Both compare the same people.

```sh
python -B -m unittest test_exposure
python -B -c 'import json, exposure, sys; from pathlib import Path; print(json.dumps(exposure.run(Path(sys.argv[1])), indent=2))' /path/to/workbooks
```

The exact UTF-8 text above the Results heading through the newline ending the last
plan paragraph was hashed before scoring. This is a local record of the design,
without independent timestamp verification. Source digests are checked in
[exposure.py](exposure.py) before workbook parsing. No benchmark scores change.
