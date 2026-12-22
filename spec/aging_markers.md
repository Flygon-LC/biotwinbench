# Can the model rank human tissue marker changes?

**The model gives the same tissue ordering as a straight line in age.** With equal weight for each age in the reported bands, both agree with 20 of 21 p16 comparisons and 7 of 10 p21 comparisons. Allowing the age weights to vary leaves only one model comparison per stain with a definite ordering. These data give no evidence that tissue-specific dynamics improve the ranking over the simple age control.

| Stain | Regions used | Systems | Pairs | Model matches | Linear age matches | Pooled age matches |
|---|---:|---:|---:|---:|---:|---:|
| p16 | 7 | 7 | 21 | 20 | 20 | 21 |
| p21 | 6 | 5 | 10 | 7 | 7 | 8 |

The [earlier direction check](aging_evidence.md) asked whether five highlighted contrasts increased. Here the question is which of two systems has the larger old-to-middle-aged ratio **for the same stain**, including comparisons without a reported significance annotation. The distinction matters. The lung p16 ratio of 0.958 is the smallest observed, and the model also ranks lung last despite predicting an increase. Rank agreement alone cannot establish a correct direction or magnitude.

## Data and units

[Idda et al. (2020), Tables 1–2 and Figures 1–9](https://www.aging-us.com/article/102903/text) provide the age bands and percentages of sampled cells positive for p16 or p21, summarized as folds relative to young donors. We divide the old fold by the middle-aged fold within each region and stain. This cancels the common young reference up to rounding. The model never takes stain measurements as input. Its quantity is the sum of persistent and transient senescent fractions of **all tissue sites**, including vacant sites in the denominator. Comparing the two orderings assumes larger marker changes might track larger changes in this latent burden. These data cannot identify the latent fractions, their durations, or secretory activity.

The [source fixture](../biotwinbench/simulators/aging_evidence.py) retains all 24 stain and region combinations. The two pancreatic regions lack a separate model system, excluding four measurements. Both stains were undetectable in cardiac and skeletal muscle. The dermal p16, splenic p21 and brain cortex p21 results were also undetectable. These seven nondetections supply no ratios. The report lists each exclusion and keeps all 13 other measurements, including eight without a middle-to-old significance annotation. It makes no inference from missing significance labels.

Both p21 skin layers map to one model system with the same donor age bands. We take their geometric mean, weighting each log ratio equally, so skin contributes once to each comparison. This is an analysis choice. It does not reconstruct a pooled percentage of skin cells. Using epidermis alone (Figure 2B) gives 7/10 model matches. Using dermis alone (Figure 2D) gives 8/10. The linear control follows both changes exactly.

## How age alone produces matching ranks

For a given curve, average the values at all integer ages within each inclusive tissue-specific band and divide the old mean by the middle-aged mean. All three curves use the same age bands.

- The **model** uses the corresponding organ system's simulated site fractions.
- The **linear age control** gives every system the same value, age divided by 1,000, with no input from the model or the marker measurements. Its ratio reduces to the ratio of the two age midpoints.
- The **pooled age control** assigns every system the mean model burden across all ten systems at each age. It preserves the common nonlinear trajectory while removing tissue identity. It depends on the simulation.

| System represented by | Middle ages | Old ages | p16 ratio | p21 ratio | Model ratio | Linear age ratio | Pooled age ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brain cortex | 40–55 | 66–79 | 1.164 | — | 2.893 | 1.526 | 2.855 |
| Colon | 43–59 | 71–77 | 1.036 | 1.200 | 2.536 | 1.451 | 2.580 |
| Liver | 41–54 | 70–84 | 5.838 | 5.211 | 3.636 | 1.621 | 3.467 |
| Lung | 51–55 | 74–76 | 0.958 | 1.153 | 2.412 | 1.415 | 2.512 |
| Renal cortex | 41–50 | 71–79 | 2.700 | 2.820 | 3.702 | 1.648 | 3.462 |
| Skin | 41–46 | 70–90 | 29.329 | 2.099 | 4.753 | 1.839 | 4.796 |
| Spleen | 41–48 | 70–83 | 8.340 | — | 3.864 | 1.719 | 3.891 |

Ratios are rounded for display. Dashes indicate nondetection. Read **down** a column to compare ranks. Direct subtraction across marker and model columns would have no measurement interpretation.

For example, p16 changed more in liver (2.16 / 0.37) than in kidney (7.21 / 2.67). The model reverses this ordering, as does the linear control (77 / 47.5 versus 75 / 45.5). This is the only p16 error. For p21, both also rank skin above liver and kidney, contrary to the two-layer skin summary. The pooled control gains one pair per stain by putting liver just ahead of kidney.

## Does assigning a curve to the correct system help?

We kept the human marker ratios, regions and age bands in place. For each stain, we assigned the simulated curves to the represented systems in every possible order without replacement, including the original labeling. We recomputed each curve's ratio in its assigned system's age bands. Permuting the already calculated ratios would move the age bands with the curves and lose the control for age. Skin still counts as one system.

| Stain | Assignments | Below original | Equal | Above | At least as high | Mean concordance |
|---|---:|---:|---:|---:|---:|---:|
| p16 | 7! = 5,040 | 1,008 | 2,514 | 1,518 | 4,032 (80%) | 0.957 |
| p21 | 5! = 120 | 21 | 60 | 39 | 99 (82.5%) | 0.715 |

The original labeling scores slightly below the average reassignment for both stains. The percentages describe this finite set of assignments. The tissues differ in biology and sampling, and we have no reason to assume their labels are exchangeable under a statistical null. These counts supply no inferential p-value.

## Scoring and age sensitivity

Each unordered system pair contributes one point for a matching order, zero for a reversal and half for a tied prediction. We divide by the number of pairs with a measurable reference order. Reference ties are excluded. A relative tolerance of 10⁻¹² handles numerical ties. No ties occur in the default run. Pairs share systems and the two stains share donors. Treating these counts as independent trials would overstate precision.

The actual donor age weights are unknown. For each system and curve, a conservative lower ratio is the smallest old value divided by the largest middle-aged value. The upper ratio reverses the extrema. These bounds allow arbitrary nonnegative age weights summing to one per band, including concentration at a single age. That is more permissive than requiring both endpoints to be represented among five donors. The report marks a pair as always concordant or always discordant only when its ratio ranges are strictly separated. It leaves overlapping or touching ranges unresolved.

For both stains, the model's skin minimum of 2.754 exceeds the lung maximum of 2.727. All other model pairs are unresolved under this test. The linear control also separates only skin and lung. The pooled control separates none. These bounds address sensitivity to age weights alone. They provide no confidence intervals for biological variation or the ordering of the published measurements.

Each tissue and age group had five cores. Sampling variation, cell composition, cohort differences and small denominators can move the observed ratios. The marker sample and model system cover different cell populations. The study is cross-sectional, and the data were inspected during development. This is an exploratory check without independent validation, parameter fitting, or causal interpretation.

## Reproduce offline

```python
from biotwinbench.simulators import aging, aging_markers

report = aging_markers.compare(aging.simulate())
for marker, result in report["markers"].items():
    for curve, score in result["scores"].items():
        print(marker, curve, score["concordance"], score["age_sensitivity"])
```

The [evaluator](../biotwinbench/simulators/aging_markers.py) requires the uninjured baseline, seed 42, original arm, with consecutive annual records from age 20 through 100 and valid site fractions for all ten systems. Middle-aged burdens used in ratios must be strictly positive. Each result includes system ratios, individual region data, score details, sensitivity to skin layer and excluded panels. The [tests](../tests/test_aging_markers.py) check the liver and kidney arithmetic, independence from source row order, ties, arbitrary age weights and invalid inputs.

Age bands and adapted marker summaries are credited to [M. Laura Idda et al., *Aging* 12, 4052–4066 (2020)](https://doi.org/10.18632/aging.102903), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The mappings, ratio summaries and controls are ours.
