# When early growth helps a telomere forecast, and where it fails

[Interactive results](demo.html) · [Simulator](../../../biotwinbench/simulators/telomere_mitolink.py) · [Local test for a new study](FRESH.md) · [Reproduce](#reproduce)

**A growth measurement helped predict later telomere readings in two fibroblast studies. The improvement was uncertain, and it reversed in bone-marrow cells.** We could not rescue the third result by changing the relative weight of the two source labs. We can also show why a tempting shortcut can fail. A simple clock that looked promising when fitted locally became worse with *every* increase in the influence of growth when moved between the two fibroblast labs.

These are retrospective observations in cultured cells. The main mitochondrial test failed. The growth tests followed inspection of both studies, and some data appeared in earlier TeloBench analyses. The local plans and digests support replay. They do not establish preregistration, blindness or protection against selecting hypotheses after seeing results. All follow-ups are exploratory. No official ranking changed.

## What the flexible model predicts

Take two early telomere readings. Estimate how much the log reading will change from the second visit to a specified later date. The history regression uses the elapsed days, their log, the earlier gap, total days since the first reading, the earlier change in log signal and that change multiplied by the ratio of time gaps capped at three. It knows the future assessment date. It has no later assay or later growth data.

The linked regression adds early population doublings per day relative to the lab's typical pace, and that relative speed multiplied by elapsed days. The typical pace is the geometric mean across the early batch, weighting donors equally. It differed by a factor of 3.17 between Sturm and Salpea (0.653 and 0.206 doublings per day). Estimating this scale in the destination assumes access to other cultures' early measurements. A single incoming sample may lack that information. Both regressions have free intercepts, standardized features and separate ridge penalties selected within the training lab by leaving out whole donors. The quadratic history control has all pair products and its own penalty search.

### Relative reduction in mean squared log error

| Test population | Donors / readings | Versus linear history | Versus quadratic history | Local fit vs local linear history |
|---|---:|---:|---:|---:|
| Sturm, trained in Salpea | 9 / 106 | +20.55% [+0.78, +30.42] | +3.81% [−13.61, +19.97] | +6.03% |
| Salpea, trained in Sturm | 4 / 111 | +3.61% [−4.73, +15.81] | +1.83% [−8.29, +15.03] | +2.84% |
| Oja, both sources equally | 4 / 8 | −43.22% [−56.42, −21.11] | −50.47% [−66.08, −25.60] | +3.35% |

Positive values indicate lower error. We average within each series, then within each donor, then over donors. Each donor counts once even if multiple cultures are available. The intervals are paired 95% percentiles from 5,000 donor resamples with predictions held fixed. They omit training and calibration uncertainty. With four donors they describe a small discrete set of possibilities. No correction for multiple comparisons was made. For local fits each test donor was removed before fitting and tuning. All three local intervals include zero. The Oja result used the mean of two predictions on the log scale. The four lines with sufficient observations contributed eight predictions.

Only five of nine Sturm donors benefited relative to the linear history control. The Salpea gain changed sign in a single-donor omission. [Individual comparisons, absolute errors, first and final visits](batch.json) · [Design](BATCH.md)

**Timing matters.** Some alternate cultures in Sturm were started in later calendar years. The original negative controls matched on culture age alone. Requiring both an eligible culture age and an earlier or simultaneous date of passage leaves 30 of 54 initially matched forecasts. The scaled regression improves by 4.82% [−4.03, +9.21] over supplying a different culture's growth on that subset. Estimating the target scale using only other donors already observed by the forecast date cuts the Sturm benefit over linear history to 5.16% [−49.30, +25.62]. The equivalent culture-age check in Salpea gives 4.09% [−3.10, +15.73]. Salpea lacks calendar timestamps in the plotted series. Eligibility still requires follow-up. [Timing audit](CALENDAR.md) · [Scores](calendar.json)

## Testing another publication after freezing the forecasts

We tested the two frozen models on [five more fibroblast lines, Fig. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4462004/#Fig3), three from donors with Friedreich ataxia and two comparison lines. We located this paper after freezing the coefficients. Its chart shows the outcomes alongside the early readings. The published brackets give only approximate timing and the earliest growth markers overlap. We used the plotted relative telomere measurements at passages 7 and 15 to predict the log change to passage 26. No coefficients or source weights changed.

**Adding growth increased mean squared error by 34.77%** against the linear history model (0.15909 vs 0.11804). Only one of five lines improved. The paired range for the gain is −97.10% to +27.29%. The result remained negative against linear history in 2,000 perturbed readings of the figure. This checks digitization, not sampling uncertainty. Of 120 possible assignments of early growth rates, 29 matched or beat the observed pairing. The growth model also trailed the quadratic history fit and repeating the last value. The percentage range against persistence is exceptionally wide because some resamples have almost no change. [Reading assumptions](EXTERNAL.md) · [All checks](external.json)

## Can a different blend save the third study?

Let w be the weight on Sturm, with 1 − w on Salpea. Use the same w for the growth and history forecasts. The difference in their squared errors is a quadratic because each forecast is linear in w. On the four Oja lines the excess mean squared log error for adding growth is approximately

    0.01425687 + 0.00709792 w − 0.01336695 w²

The minimum on [0,1] is **+0.007988**. The minimum remains above +0.00407 after deleting any one donor and recalculating the batch scale. Allowing every later length marker to move two pixels vertically with the inputs held fixed leaves a conservative lower bound of +0.00765 on the full set. Independently moving all chart coordinates by up to two pixels preserved the result in 500 of 500 simulated readings. These checks cannot resolve a misidentified series or systematic differences in the assays. The equal-weight blend without growth still lost to repeating the second measurement (MSE 0.03347 vs 0.01463). A distinct illustration using the changing group averages in Bonab failed even more strongly. It carries no donor-level interpretation.

This conclusion concerns the two specified fitted models and shared source weights. Different models or a locally fitted transition could behave differently. [Mixture test](MIXTURE.md) · [Exact coefficients and perturbations](mixture.json)

## What we learned about the simple clock

We tested a fixed-origin transition that predicts log change as a fitted slope times days times initial growth speed raised to power p. Zero gives a daily clock. One counts extrapolated doublings. At p = 0.5, local fits reduced squared error by 3.52% in Sturm and 5.03% in Salpea relative to the daily clock. When transferred, the same choice increased error by 315.87% and 25.22%, respectively. A donor's own growth can still work better than growth borrowed from a different culture while losing to a forecast that omits growth altogether.

**The full unscaled transfer curve rises on [0,1] in each direction.** This also holds after separately dropping each training donor and each test donor, 26 checks. Holding the input values fixed, the [interval code](envelope.py) bounds the sign of the error derivative between the plotted grid values. For exposure x = days × speed^p define A as the weighted sum of x times observed log change on the source, and B as the weighted sum of x². Define C and D similarly on the destination. The refitted slope is A/B. Up to a constant the test loss is D(A/B)² − 2C(A/B). Multiplying the derivative by positive B³ removes denominators. The code encloses the resulting expression with outward-rounded integer intervals and subdivides intervals as needed. An independent implementation separately verified the signs. The bound holds for the extracted data and these mathematical assumptions.

The same monotonicity held when later measured growth was supplied as a diagnostic. **It failed with two-point averaging and in the control-only subset.** Re-estimating typical speeds in the destination also changes the result. This rules out a specific shortcut on these data. It cannot establish or exclude a biological mechanism. [Clock test](RATE.md) · [Full grid](rate.json) · [Scaling analysis](SHIFT.md) · [Bounds and exceptions](shift.json)

## Earlier negative tests and corrections

- [Initial test](PLAN.md) and [results](results.json). In rolling forecasts with two recent visits, adding prior mitochondrial DNA copy number changes to a separately tuned time, telomere and growth model raised telomere squared error by 2.98% in Sturm and 0.34% in Salpea. Neither paired interval excludes zero. Mitochondrial copy number is an assay readout. Shared measurement effects are possible.
- [Growth follow-up](GROWTH.md) and [results](growth.json). Gains from prior growth varied with how frequently the target was available. In one transfer with intervening telomere readings hidden, a 35.18% improvement reversed when a training donor was dropped. The selected growth penalty fell from 0.1 or above in other omissions to 0.01 in that split.
- During review the initial ridge comparison included a future observation index. The corrected `ridge` excludes that column. The original result is retained as `ridge_count`. The clock derivation uses neither. The calendar review above also records the limits of culture-age substitutions. The rolling checks match complete triples only, and observations in a series overlap.

## Public sources

- [Sturm et al.](https://doi.org/10.1038/s41597-022-01852-y) and the [longitudinal table](https://doi.org/10.6084/m9.figshare.18441998.v2). We used two control settings in human fibroblasts. The series include different donor backgrounds. The intracellular copy-number field is distinct from cell-free DNA.
- [Salpea et al.](https://doi.org/10.1371/journal.pone.0073756), [Figure S4](https://pmc-oa-opendata.s3.amazonaws.com/PMC3781104.1/pone.0073756.s004.pdf). We aligned markers across three panels by donor, condition and nearest integer day, averaging duplicate days. There were 149 matched visits across 19 series. Eighteen series had three or more visits. Published curves include multiple conditions.
- [Oja et al., Figs. 2 and 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC5763576/#Fig2). We aligned 20 telomere observations in six lines by passage and marker shape. The largest discrepancy in cumulative doublings between plots was 0.239. Different tissue, assay and culture schedules change together. This cannot isolate which change mattered.
- [Bonab et al., Table 1](https://doi.org/10.1186/1471-2121-7-14). This illustration uses rounded average interval lengths and net growth, including intervening visits. The published third row is interpreted by its position in the sequence.

Net population doublings can differ from divisions along a cell lineage. These assays do not measure proofreading, telomerase activity or cancer risk. The study does not show a safe intervention or establish a human aging mechanism.

## Reproduce

The [offline demo](demo.html) needs no installation. The [new-study protocol](FRESH.md) can score local data without the original workbooks using the frozen [coefficients](coefficients.json). For the complete replay run from the kit or repository root. Tested with CPython 3.14 on Linux.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r studies/telomere/mitolink/requirements.txt
.venv/bin/python -m unittest tests.test_telo_mitolink tests.test_telo_mitolink_transfer
.venv/bin/python -m studies.telomere.mitolink.replay
.venv/bin/python -m studies.telomere.mitolink.replay "$HOME/.cache/telobench-mitolink" --download
```

With no cache argument the command verifies the plan hashes, cross-checks archived score identities and regenerates the demo in memory. The last command downloads five pinned public files outside the checkout and reruns all analyses, including a separate implementation of the first test. Omit `--download` on subsequent runs. The ZIP includes only code, study notes, coefficients and aggregate outputs. Source measurements stay outside the kit.
