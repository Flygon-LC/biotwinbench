# What can the adult simulator tell us about molecular aging?

[Reproducible report](../evals/aging_molecular.json) · [Calculations](../biotwinbench/simulators/aging_molecular.py) · [Adult simulation pilot](aging_simulation.md)

All six submitted programs passed the original telomere and mutation tests. **Different rates of telomere extension, proofreading and repair can give identical scores.** Here we check what is lost when blood cells share one trajectory and a tissue has just one mutation count. These are retrospective comparisons with published group measurements outside the original 75 targets. They carry no leaderboard points.

Run `biotwinbench aging-molecular` offline to reproduce the JSON. The [tests](../tests/test_aging_molecular.py) additionally load the [archived control](../evals/aging_simulation_v1/simple.json) and execute both parameter sets through the [pilot driver](../biotwinbench/challenge/aging_program.py).

## Two mechanisms with the same net changes

| Annual term | Simple control | Alternative |
|---|---:|---:|
| Telomere loss (bp) | 40 | 60 |
| Effective extension (bp) | 10 | 30 |
| Copying errors | 3,000 | 3,000 |
| Fraction corrected by proofreading | 0.90 | 0.80 |
| Fraction of remaining errors repaired | 0.90 | 0.95 |

Net length change is extension minus loss. The mutation increment is the number of errors times both escape fractions, plus a background term set to zero here. Both examples give −30 bp and +30 mutations per year. The rest of the equations see the same two stocks. All 75 projections agree to nine decimal places. These are illustrative parameter choices.

## A single blood rate misses differences between cell types

[Lin et al., Figure 1B and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC5421624/#F1) report longitudinal means over roughly five years in the Baltimore Longitudinal Study of Aging. We use the first follow-up with terminal restriction fragment measurements. The longer follow-up used another assay. Negative values indicate shortening.

| Blood sample | Participants | Mean change (bp/year) | Simple control minus mean |
|---|---:|---:|---:|
| Peripheral blood mononuclear cells (bulk) | 201 | −28 | −2 |
| T cells | 193 | −25 | −5 |
| B cells | 143 | −52 | +22 |
| Monocytes | 153 | −28 | −2 |

B cells lost 27 bp/year more than T cells on average. Reusing one blood rate gives a difference of zero. Giving each of the three subsets equal weight and excluding bulk, the control misses by 9.67 bp/year on average. Even choosing the best common rate after seeing these means leaves **9 bp/year mean absolute error** at the median of −28. Optimizing the worst miss instead gives a lower bound of 13.5 bp/year, half the observed range.

These bounds concern three published means. Participant sets overlap and differ in composition. The study's 50 bp/year threshold for classifying individual changes cannot serve as uncertainty on these means. We cannot infer the paired difference or rate for a particular person.

[Lin et al., Table 1, model 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5421624/#T1) also report a positive association between T-cell telomere length and measured telomerase activity after adjustment for age and sex (β 0.16, reported SD 0.04, 320 visit samples). The report leaves this prediction null. The driver lacks a mapping from effective extension to the activity assay and has no sample distribution for the regression. The coefficient cannot be read as bp gained per year.

## Does a substitution rate predict small insertions and deletions?

[Robinson et al., Figure 1 and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC8492474/#Fig1) fitted rates across ages in 109 histologically normal intestinal crypts from 13 people with inherited proofreading variants. Their reference rates come from earlier work. The table uses annual single-base substitutions (SBS) and small insertions and deletions (indels). Brackets give the published 95% intervals where available.

| Group | SBS/year | Indels/year | Indels/year implied by SBS ratio |
|---|---:|---:|---:|
| Reference | 49 [46, 52] | 1 | Anchor |
| POLE L424V | 331 [259, 403] | 13 [10, 16] | 6.76 |
| POLD1 S478N | 152 [128, 176] | 44 [35, 53] | 3.10 |
| POLD1 D316N or L474P, pooled | 58 [51, 65] | 12 [9, 16] | 1.18 |

With identical inputs a fixed pilot program gives zero difference in mutation burden between groups. It has no genotype input or separate SBS and indel outputs. We therefore leave its class-specific predictions null and test an additional assumption separately. Let each group match its SBS rate exactly, then multiply the reference indel rate by the same factor, SBS divided by 49.

**The first two carrier groups switch order across mutation classes.** The largest SBS rate belongs to the POLE group, while the POLD1 S478N group has the largest indel rate. The shared multiplier misses indels by 19.32 per year on average across the three groups, compared with 22.00 for the unchanged reference. This calculation uses rounded point estimates. It provides neither uncertainty intervals on ratios nor a prediction on independent donors. Crypts within one person share a background, and the last group pools two variants.

These comparisons identify separate targets for a richer model. Blood cell identity, measured telomerase activity, and the distribution of mutation classes each carry information that the pilot's net changes leave unresolved. Matching these summaries alone would still leave the underlying enzyme rates uncertain.
