# Can a blood finding travel to the lung?

[Interactive comparison](demo.html) · [First plan](PLAN.md) · [Main results](results.json) · [Second plan](SCALE.md) · [Second results](scale.json)

**The lung readings carried a signal, but we could not establish a predictive advantage over simpler models.** A rule from a US blood study ordered deaths correctly in 64.7% of comparable pairs in a Dutch lung biopsy series, counting prediction ties as half. All 462 comparisons came from just 34 people. On resampling whole people, the error reduction ranged from a 14.1% loss to a 27.8% gain against even odds. A simpler two-group rule had lower average error. Neither test met the criteria for taking the result forward.

This unranked retrospective study asks about a measurement taken before a later outcome. It measures neither telomerase activity nor polymerase errors. It cannot identify why someone died, estimate treatment effects, or show that extending telomeres would be beneficial. It is unsuitable for individual prognosis.

## Which measurements and dates are known?

- [Adegunsoye et al., 2023, Figure 6C](https://pmc.ncbi.nlm.nih.gov/articles/PMC10023792/figure/Fig6/) report an adjusted hazard ratio of 1.55 (1.33–1.80) in the idiopathic pulmonary fibrosis subgroup (735 people). We took shorter leukocyte telomeres to be adverse, following [the results text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10023792/) and panels A and B. The caption says increase. We also scored the reverse direction. The two-group alternative uses the pooled estimate of 2.24 in panel B, which differs in population and adjustment.
- [Snetselaar et al., 2017](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0189467) provide a [public workbook](https://doi.org/10.1371/journal.pone.0189467.s002). We selected sporadic idiopathic pulmonary fibrosis and counted months from diagnostic biopsy. We interpreted the ambiguous status label “1=diseased” as a death. The loader checks this against the published survival medians in the shorter and remaining groups (22 and 63 months for whole lung, 26 and 60 for preserved AT2 cells) and nine deaths among the 15 microscopy cases.
- The Dutch analysis censors transplant. The US endpoint includes it. The US estimate came from adjusted blood measurements. We used raw lung T/S, the ratio of telomeric to single-copy DNA signals. The table lacks individual age, lung function and treatment. We cannot reproduce adjustment or test gains beyond standard clinical predictors. Tissue composition, measurement timing, censoring, disease severity and selection into biopsy could all affect the result.

## How we tested the rule

Assign groups 0 through 3 from the longest to shortest readings using midranks in the target batch. A person's relative rate is 1.55 raised to their group number. For two people, divide one rate by the sum of both rates. This ordering probability assumes proportional hazards, comparable ascertainment and suitable censoring. It does not estimate five-year absolute risk. The groups use the whole batch's measurements without survival labels. A new sample alone cannot set these cutoffs.

Compare a death through month 60 with another person observed strictly longer. Drop tied times. There were 22 such deaths among 34 people and 26 deaths over full follow-up. We average squared probability errors over eligible pairs. Even odds always gives 0.250. Percentage gain equals 100 times one minus the ratio of the four-group error to the comparator error.

| Comparator | Squared error | Gain from four groups | Paired 95% range |
|---|---:|---:|---:|
| Four-group US rule | 0.2195 | — | — |
| Even odds | 0.2500 | +12.19% | −14.06 to +27.79% |
| Locally fitted quartiles | 0.2325 | +5.57% | −8.09 to +18.80% |
| Locally fitted continuous ranks | 0.2429 | +9.63% | −6.59 to +19.06% |
| Locally fitted cubic | 0.2688 | +18.34% | −21.67 to +40.53% |
| Two-group US rule | 0.2115 | −3.79% | −15.30 to +9.65% |

Every local fit excludes all training comparisons involving either test person. We refit with the same penalty using only the other outcomes. The [simulator module](../../../biotwinbench/simulators/telomere_lung.py) subtracts the two people's contributions before solving. [A second calculation](audit.py) explicitly deletes those pairs and solves by least squares. Both use the same source loader.

The 2,000 participant bootstrap draws recalculate ranks and fits, holding US estimates fixed and keeping copies of the same person together. These percentile ranges omit uncertainty in source selection and multiple testing. Gain over even odds remained positive on every single deletion (8.08–16.40%), at 36 months (12.41%) and over all follow-up (11.88%). Reversing direction raised error to 0.3331. Randomly reassigning tissue measurements produced a one-sided tail of 0.0166 over 9,999 shuffles. That checks for exchangeability. It cannot establish the precision of a gain over a competitor or rule out confounding.

## The blood comparison depends on the control

For 26 people with both readings (15 deaths through month 60, 252 pairs), using the same fixed rule gave errors of 0.2294 in lung and 0.3458 in blood. Blood ordered just 32.7% of pairs correctly. The dates of the blood draws are unknown. This is a diagnostic comparison only.

Letting the blood model learn locally lowered its error to 0.2266. Fitting both measures gave 0.2233. Keeping the US lung rule fixed and fitting the remaining error from blood gave 0.2058. That last gain over locally fitted blood was 9.20% (−22.24 to +37.71%). Adding a product term to the joint fit gave 1.79% (−34.56 to +35.23%). Neither comparison establishes added information.

In 15 people with microscopy and follow-up (8 deaths through month 60, 76 pairs), the gain for type II alveolar cells over neighboring cells switched from −25.60% in preserved areas to +16.24% in scarred areas. Both ranges included zero. These overlapping samples do not establish cell specificity or provide an independent replication.

## What happens without a reference batch?

After seeing the first results we tested a continuous rule from [Stuart et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4136521/). The Dallas sensitivity analysis censored transplants. We used 0.35 per unit of log T/S, assuming natural logs and testing two other bases. A common multiplicative assay shift cancels within each pair. This still assumes the blood slope applies in lung. The US studies may overlap.

On the same 34 people, error fell 3.53% (−2.92 to +10.36%) against even odds and 1.26% (−15.29 to +12.62%) against a fitted rule that only uses which reading is shorter. At each death we also asked which person in the remaining risk set died. Average natural log gains over uniform probabilities were 0.038 for Dallas, 0.131 for four groups and 0.153 for two groups. All three ranges crossed zero. See the [sensitivity results](scale.json) for log bases, cohort estimates, coefficient extremes and fixed cutoffs.

## Replay

We knew the published associations before selecting the test. The two plans have local checksums without external registration. Source checksums pin the spreadsheet, figure and manuscript. The coefficients are transcribed, so check the cited sources when reviewing. The bundle contains aggregate results and code only. Respect the source terms and use a private cache outside the checkout.

From the project root with Python 3.14, run the following. In the extracted bundle use the root replay.py instead.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_lung
python studies/telomere/lung/replay.py ~/.cache/telobench-lung --download
```

Omit --download for a local replay. The verifier checks both score files, direct pair deletion, risk-set calculations and the script-free demo. Source changes stop the replay. No participant records belong in the archive.
