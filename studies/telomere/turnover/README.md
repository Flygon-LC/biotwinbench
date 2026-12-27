# What can the first blood draw tell us?

[Open the offline demo](demo.html) · [Results](results.json) · [Model and refits](../../../biotwinbench/simulators/telomere_turnover.py)

**We could estimate one cell type’s change from the other more reliably than
we could forecast it from the first visit.** In a small family study, a second
starting measurement lowered average forecast error. The result was sensitive
to family composition and how the model represented change. A second study
did not resolve the direction of the gain. The fixed biological rule failed
its comparison against a regression trained on the same inputs.

All results are retrospective estimates from figures. The underlying
measurements and timing of the studies differ. We never combine people across
papers. These results do not establish a rate of aging, a benefit from
telomerase, a cancer mechanism or a treatment effect. No leaderboard changes.

## Reproduce the study

The browser demo needs no network, dependencies or server. Its final section
checks the best possible error reduction for your own published R². To rebuild the
numbers from the two published PDFs, five article graphics and a public assay table, use Python
3.14.4 on Linux and run from the repository or extracted bundle root.

```sh
python3.14 -m venv /tmp/turnover-env
. /tmp/turnover-env/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m pip install -r studies/telomere/turnover/requirements.txt
python -m unittest tests.test_telo_turnover
cache=$(mktemp -d)
python -m studies.telomere.turnover.verify "$cache" --fetch
python -m studies.telomere.turnover.verify "$cache"
```

In the bundle, run `sha256sum -c SHA256SUMS` before any edits. The first
verification reads [pinned URLs and hashes](sources.py) and the
[graphic hashes](stress.py). The second works from the private cache.
The verifier checks every decision file and aggregate at seven significant
digits, then rebuilds the HTML in memory. Three False results are expected
scientific outcomes. A successful verification ends with the agreement
message. To make another archive run
`python -m studies.telomere.turnover.package /tmp/TeloBench-turnover.zip`.
No figure, individual observation or fitted patient trajectory is distributed.
Third-party works remain subject to their publishers’ terms. The variance
example below uses published summaries transcribed in [diagnostics.py](diagnostics.py).

## What the first visit predicts

[Alter and colleagues, Figure 3](https://haematologica.org/article/view/6236)
show nine people with dyskeratosis congenita in five families. The median
follow-up was 5.5 years, range 4.9–7.0. We withheld a whole family, fitted on
the other four, and repeated until everyone had a prediction. We scored the
later lymphocyte telomere length. Models using the first visit receive no
later measurement. Family assignment and early endpoints were digitized
retrospectively from the complete plotted lines.

| Information available | Root mean squared error (kb) |
|---|---:|
| Repeat the initial lymphocyte length | 1.016 |
| Add the other families’ mean change | 0.561 |
| Ridge regression on initial lymphocyte length | 0.582 |
| Ridge on both starting lengths | 0.519 |
| Also use the granulocyte change during follow-up, refitting its coefficient | 0.506 |
| Force the coefficient on that change to one, refitting the baseline terms | 0.589 |

Only the first four rows are forecasts. The last two are exploratory
[follow-up checks](HISTORY.md). In each regression, center inputs and divide
by population standard deviation in the training fold alone. Use an unpenalized
intercept and a ridge penalty of one on summed squared errors. Report
100 × (1 − model RMSE / comparator RMSE). Positive values favor the model.

**The apparent five-year gain depends on the comparison.** Both starting
measurements reduce error by 10.84% against one, and 7.47% against adding
the mean change. Omitting a family and refitting still gives at least 4.23%
against the single starting measurement, but as low as −2.93% against the
mean change. Regressing change instead of the later level at the same penalty
changes the one- and two-input errors to 0.579 and 0.589 kb. This is a small
illustration of how a different shrinkage target can reverse a result.

The 95% percentile interval for the 10.84% gain spans −17.50% to +45.33%
in the 4,000 family resamples. Exact enumeration of the 2,820 eligible
ordered resamples gives the same endpoints. The remaining 305 of 3,125 draws
represent fewer than three distinct families. Copies always stay together
in held-out folds. With so few families even the exact distribution is only
descriptive. [The original test](PLAN.md) failed.

**A second measurement at the later visit changes the question.** Copying
the granulocyte change without calibration gives 0.404 kb. A slope fitted
through the origin in the separate surgery study, frozen and applied to the
nine raw changes, gives 0.404–0.461 kb. Relearning just the mean offset locally
with a fixed unit slope gives 0.484 kb. This beats the mean-change rule by
13.71% overall and loses by up to 5.15% after deleting a family. These
comparisons do not adjust for both starting values.

The [line reader](alter.py) uses colors for families and the horizontal
endpoints within each color to distinguish two relatives. One merged pair
and one obscured endpoint require cross-panel alignment. Other anchors agree
within a pixel. Varying the stroke radius, ink threshold and horizontal
offset across 27 combinations gives a gain of 10.25–11.45% against one
starting measurement. Coordinated shifts of 0.02 kb per endpoint against
the estimated gradient can turn the 7.47% gain against mean change into
a 0.98% loss. That is a counterexample, not a frequency estimate.

## What can be recovered from anonymous charts?

[Rolles and colleagues, Figures 2 and 4](https://doi.org/10.1038/s41598-022-27196-6)
plot lymphocyte and granulocyte changes in two separate panels after bariatric
surgery. We assume the 32 granulocyte observations are a subset of the
35 lymphocyte observations. The charts cannot prove the underlying matches.
Figure 2 labels the changes age-adjusted. Figure 4 calls them absolute.
Their sorted values differ by less than 0.006 kb in either cell type, so
we cannot verify that the authors applied a separate age correction.

[The reader](sources.py) uses each vector circle’s diameter and the horizontal
30–80 and vertical −3 to +4 tick spans. Reconstructed BMI regressions give
R² of 0.0358 and 0.0412, consistent with the printed values. Keep **every**
one-to-one assignment within the indicated starting BMI discrepancy, with
three lymphocyte points unused. No assignment is chosen by its predictive
performance. A wider window means greater ambiguity. The method makes no
probability assignment to the alternatives.

| BMI window | Assignments | Copy other change vs zero | Fixed link vs refitted BMI curve |
|---|---:|---:|---:|
| 0.05 | 8 | +22.11 to +45.73% | +12.45 to +39.35% |
| 0.10 | 16 | +14.78 to +45.73% | +5.17 to +39.35% |
| 0.20 | 384 | +14.67 to +46.04% | +4.70 to +39.71% |
| 0.30 | 1,152 | +13.84 to +46.34% | +3.76 to +40.04% |
| 0.50 | 695,296 | −39.71 to +48.46% | Outside plan |

The copy column uses neither fitted terms nor BMI after assignment. The fixed
link fits lymphocyte change minus granulocyte change on an intercept, starting
BMI and its square. The comparator refits the same curve on lymphocyte change
alone. Both hold out one person at a time. The change in the second cell type
requires the same follow-up visit as the target. Independent optimization
of the copy-to-zero squared error ratio reproduces all five extrema. Binary
search over allowable gaps finds the first possible loss at about 0.304 BMI
units for the chosen axis calibration. This is a threshold for chart ambiguity.

**Specificity and uncertainty tell different stories.** At 0.05, none of 4,999
random permutations of granulocyte change scored as well as the matched
fixed rule in any assignment. The descriptive fraction including the original
is 1/5,000. Neighbor exchanges give 1.557–1.709 kb error, compared with
0.639–0.922 kb matched. Blocks of horizontally ambiguous points held out
together still give at least 15.26% lower error against the refitted curve.

Yet the lower endpoints of 4,000 paired bootstrap 95% intervals for the
fixed link against the refitted BMI curve range from −28.03% to +10.87%.
At least five distinct people must appear, copies are held out together,
and each fit is repeated. All one-person deletions favor the link against
that refitted comparator. The in-sample quadratic with access to the answers
cuts the minimum apparent advantage to 4.36%, below the 5% target, and
one deletion reverses it. The free-slope model scores 0.610–0.844 kb and
beats the fixed link in all eight assignments. Under independent coordinate
perturbations up to ±0.01 kb, the worst-case triangle inequality still
guarantees a 5.87% gain against the refitted curve at fixed horizontal
positions. These are conditional bounds, separate from sampling uncertainty.

## How big would shared measurement error have to be?

This [post-score test](STRESS.md) conditions on the two surgery figures
representing the same changes. We keep all weight-loss group assignments
consistent with both plots within 0.01 kb. Twelve patterns remain at the
primary BMI window, covering all eight assignments. At 0.02 kb the same
patterns remain. Adding the measured granulocyte change with a free slope
to a refitted quadratic BMI model including the weight-loss group reduces
held-out error by **18.49–42.33%** across the 12 patterns. Body weight change
also needs follow-up. At the 0.30 BMI window the minimum gain is 12.28%.

A sample-specific shift common to both cell measurements can mimic
biology. After regressing both changes on the four control terms, residual
covariance C is 0.668–0.887 kb² using 28 residual degrees of freedom.
If errors are independent between visits, identical between cell types
within a visit, and unrelated to the covariates and true changes, they
contribute 2σ². With zero true covariance, σ = √(C/2) gives **0.58–0.67 kb
per visit**. Each residual variance is at least C, so this explanation
is compatible with those second moments. A constant error shared across
all samples would be absorbed by the intercept. Different loadings or
serial correlation would change the calculation.

This is a required noise size under specific assumptions. It is not an
estimate of the actual noise. [Aubert and colleagues, Figure 2](https://pubmed.ncbi.nlm.nih.gov/21663926/)
report a 0.2 kb standard deviation for repeated lymphocyte measurements of
one sample. That study gives no bound on the shared component here.
Separately, [a six-month study](https://www.jcdr.net/ReadXMLFile.aspx?id=5684)
reports healthy control change SDs of 0.046 and 0.214 kb. If both concern
the same five controls, even perfect positive correlation leaves residual
SD at least |0.214 − 0.046| = 0.168 kb for a unit link. The very small sample
and unverified paired denominators make this a conditional check only.

## When the extra charts change the answer

[Biegler and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4479406/)
plot a fluorescence index for CD14+ and CD14− cells at baseline and change
over four months. These are different populations and units from the kb
studies. The means of all four 22-point change plots are negative while
the prose gives positive signs. We use the plotted signs without resolving
the discrepancy. The original authors’ adjusted correlations answer a
different question.

The [two-chart comparison](BIEGLER.md) links panels only by shared axes.
Figures 3 and 4 intersect on change, and both Figure 4 panels show the
same distress scale. Every combination within two coarser pixels counts,
including multiple paths to the same assignment. Fit change using only the
target’s baseline and then both baselines, with the same ridge rule as above.
Holding out each observation, the gain for CD14− spans **−16.95 to +27.52%**
across 663,552 paths. One pixel permits 55,296 paths and also leaves
the direction unresolved. This exercise requires the plotted outcomes
to align panels, even though no future reading enters the forecast.

Requiring the 17-point subset in Figure 5 to agree leaves 192 paths
at two pixels. The gain spans −5.87% to +5.79%. Also requiring
Figure 6 leaves one possible alignment with a 4.86% loss, and no solution
at one pixel. This fragile reconstruction does not verify any true matches.

A separate exploratory model estimates the later **level** given both
starting levels. Adding the observed change in the other population with
a refitted coefficient cuts CD14− error by 14.74–44.34% over the 192
three-chart paths. The full two-chart range includes a 19.68% loss.
A simple linear regression can exploit the concurrent reading. We have
no proof of a mechanism or reliable future gain.

## A quick way to rule out a proposed gain

[Proof, labels and conditions](CEILING.md) · [Baltimore Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC5421624/)

If R² is the ordinary one-predictor value with an intercept for the same
cases, **100 × (1 − √(1 − R²))** is an upper bound on leave-one-out RMSE
reduction versus the refitted mean. This holds for a fixed slope, refitted
least squares, and fixed-penalty ridge on a single training-standardized
predictor. It also holds if the best common blend of the refitted line and
a fixed slope is chosen with hindsight. A ceiling cannot establish a win.

The figure reports R² for annual rates of change over roughly five years.
It does not define the R² calculation fully. These results are conditional.

| Plotted target | Input | Reported R² | Upper limit allowing rounding |
|---|---|---:|---:|
| Mixed blood cells (PBMC) | T cells | 0.1324 | 6.86% |
| Mixed blood cells (PBMC) | B cells | 0.0469 | 2.38% |
| T cells | B cells | 0.0176 | 0.89% |
| T cells | Monocytes | 0.0233 | 1.18% |

Only the first could reach the 5% target. T cells themselves contribute
to the mixed sample. These are different cell populations from Rolles.
The bound applies to one predictor and a training-mean comparator. It does
not exclude a multivariable forecast or address an intervention.

In a check using [20 men with two assays](https://zenodo.org/records/3929510),
simple regression of Southern blot measurements on qPCR reduced leave-one-out
error by 53.75% at the first visit and 44.16% at the second. For their
changes it gained 2.71%, well below the 12.19% upper limit. The reverse
direction gave 7.64% on changes. The same people contributed to both visits.
This illustrates why a high ceiling is insufficient. We had used this study
before. These are comparisons of assays, without a biological link claim.

## What would change the conclusion?

A direct test needs a cohort with unambiguous paired measurements, independent
repeat readings that quantify correlated error, and later outcomes for people
outside model development. Keep baseline forecasts separate from estimates
requiring follow-up. Fit controls on the same people, include a change model
and a level model, hold out entire families, and report the error in kb.

The study plans are local records. Their digests detect edits and cannot
prove timing. The articles, counts and some earlier results were already
known. The extra charts, covariance calculation, exact resampling, conditional
fits and optimal assignment check are exploratory. No multiplicity adjustment
was made. All estimates are conditional on the plotted cases.
