# Whose tumor matters?

[Interactive comparison](demo.html) · [Aggregate results](results.json) · [Original plan](PLAN.md)

A tumor signal travels across projects. Much of its apparent predictive value also travels across people. **The model cannot yet reliably tell which blood sample belongs to which tumor.** We tested the extra value of the correct pairing, without attempting to identify any person.

In the US project subset, using other people's average adjustment gave a slightly smaller error than using the person’s own. In the remaining projects, using the correct person helped one model by 2.15%. That result merits a new test with samples prepared independently. Neither arm establishes a mechanism.

This unranked retrospective study adds a measurement model and checks for shared effects to TeloBench. The outcome is a rate of DNA fragments with telomere fusion patterns. It is a simultaneous measurement. These data cannot establish that a tumor released the material, diagnose cancer, measure copying fidelity, show the effect of activating telomerase, or forecast longevity.

## What we knew and when

We knew the published associations before writing the [local plan](PLAN.md). We checked file structure, joins, missingness, class counts and the agreement of assay labels and rates. The C-circle test was primary and failed. The paired analysis motivated three successive checks. Each has its own local plan and digest. The later checks reuse outcomes and are exploratory. No public preregistration, independent investigator or multiplicity adjustment. Projects overlap within one consortium and earlier TeloBench studies use some of these people. Never add these sample counts together as independent replications.

## The main assay check missed its standard

The [fusion study](https://doi.org/10.1038/s41467-023-44287-8) provides the fusion rates in Supplementary Data 1 and C-circle labels in Figure 2C. Both directional rates match the corresponding sample in all 95 tumors. The [reply supplement](https://doi.org/10.1038/s41467-021-21796-y) agrees on all 95 labels and adds detailed repeat measurements. The [original assay analysis](https://doi.org/10.1038/s41467-021-21794-0) explains the difference between a molecular assay and a mutation proxy. A C-circle is a marker of alternative lengthening of telomeres. This test concerns that marker.

Fit on one tumor type and test on the other. These directions share data. Lower Brier score means smaller mean squared probability error. Higher AUC means better ranking. The pairs of numbers are Brier / AUC.

| Held-out tumors | Content and context | Detailed control | Plus inward and outward fusions | Brier gain vs detailed, 95% refit range |
|---|---:|---:|---:|---:|
| Pancreatic endocrine, 23 positive of 53 | .224 / .919 | .171 / .899 | .164 / .904 | +.0072 [−.0209, +.0312] |
| Melanoma, 7 positive of 42 | .207 / .841 | .151 / .678 | .144 / .759 | +.0072 [−.0262, +.0624] |

The detailed control adds nine singleton repeat distances and two structural measures. No inferred ALT calls or trained ALT probabilities enter the model. Repeat distances use published preprocessing that can span held-out samples. We fit logistic ridge separately for each input set with training medians and scales. Conditional swaps between neighbors in control-risk order gave tail fractions .0016 and .5366. The full model fell short of the simpler content model's AUC in both directions. Resampling training and test donors separately 2,000 times allowed either sign of the Brier difference. Fixed-fit intervals alone would have made the first gain look more certain.

## What survived a change in project?

Use 1,604 distinct people with whole blood and another 427 with a matched comparison tissue. Predict log(1 + 100 × total fusion rate) in that second specimen. The basic ridge model has histology, age, sex, both coverages and endogenous chromosome 9 signals, tumor purity, ploidy, tumor/control telomere ratio and mutation flags. Add the tumor’s inward, outward and total log-transformed rates. The five-fold error reduction was 6.13% in blood and 5.99% in tissue. These fits use information from the second specimen.

The [project check](TRANSPORT.md) adds both absolute telomeric contents, structural variation, repeat distances, genome doubling, chromothripsis and project indicators. We linked the [PCAWG telomere supplement](https://doi.org/10.1038/s41467-019-13824-9) to [UCSC Xena](https://pcawg.xenahubs.net/) specimen-to-donor and project codes for every pair. The folds exclude all training donors from the held-out project or histology. The two models in each comparison are fitted separately. Reported gains are 100 × (1 − linked MSE / control MSE). Percentages refer to squared prediction error on a log scale.

| Test | Blood, 41 projects | Tissue, 27 projects |
|---|---:|---:|
| Project held out, ridge | +11.28% [5.68, 15.78] | −1.91% [−13.92, 3.42] |
| Project held out, Extra Trees | +6.92% [4.01, 10.62] | +2.22% [−4.07, 6.16] |
| Histology held out, ridge | +7.57% | −1.17% |
| Histology held out, Extra Trees | +6.97% | +0.47% |
| Train on the other specimen group, excluding the destination project, ridge | +6.46% | +1.49% |

In the blood project test the paired ridge gain shrank to 3.94% [−0.39, 7.39] after removing group averages in eligible strata. The project-held-out ridge gain on the original rate scale was 15.45% [3.87, 47.34]. Tumor fusion inputs did little for the blood chromosome 9 endpoint (−0.55%) or the balance of outward versus inward rates after controlling for totals (−0.03%). The chromosome 9 swap test in the initial folds did show sensitivity to pairing, so this negative control is mixed. In eight additional glioblastomas in Figure 4 the exact two-sided rank tests were unconvincing for blood (ρ −.244, p .564) and serum (ρ −.146, p .743). We excluded the overlapping PCAWG group from this check.

## Hiding the blood readings

The [origin check](ORIGIN.md) splits by the project code suffix US versus all others, then reverses training and testing. These suffixes cannot identify where specimens were processed. The inputs are age, sex, histology, purity, ploidy, tumor coverage, tumor chromosome 9, mutation flags, genome doubling, chromothripsis and tumor telomeric content. The model sees no explicit blood measurements, repeat distances or paired ratios. Public tumor annotations can themselves depend on processing with a matched control.

| Destination | Training mean MSE | Ridge without → with | Ridge gain and 95% refit range | Trees without → with |
|---|---:|---:|---:|---:|
| US, 533 | .960 | 1.020 → .944 | +7.39% [−9.59, 16.33] | 1.009 → .898 |
| Other, 1,071 | 1.277 | 1.233 → 1.170 | +5.06% [−3.93, 15.58] | 1.219 → 1.135 |

The US comparator lost to the training mean. The tree gains of 11.03% and 6.82% are against their respective refits. The ridge ranges resample whole projects on *both* sides 2,000 times. All other project ranges here use 4,000 draws of evaluation projects with predictions held fixed. They omit training uncertainty. Project membership cannot isolate processing effects.

## Could a stranger supply the same adjustment?

The [peer check](PEERS.md) retains groups of ten or more within a project and histology. It removes 59 people. For each person start with their original baseline prediction. Add either their own full-minus-baseline adjustment or the average adjustment from everyone else in that group. This replaces the entire refitted change, including changed coefficients on common inputs. The peer prediction uses other test inputs, never their blood outcomes.

| Destination | Model | Own gain | Peer gain | Own gain relative to peer, 95% range |
|---|---|---:|---:|---:|
| US, 507 | Trees | 10.97% | 11.95% | −1.12% [−5.72, 2.81] |
| Other, 1,038 | Trees | 7.27% | 5.23% | +2.15% [0.86, 3.71] |
| US, 507 | Ridge | 8.07% | 10.60% | −2.84% [−7.41, 1.05] |
| Other, 1,038 | Ridge | 5.24% | 5.19% | +0.05% [−1.62, 1.14] |

We also trained models solely on within-group differences and added the same training grand mean to both forecasts. Extra Trees gained 1.64% outside US projects and lost 3.19% inside. Ridge lost 0.53% and 2.74%, respectively. The tree result did not repeat on the other side. This pattern is compatible with population structure, shared processing, common biology or a mix. There is no reliable demonstration of person-specific transfer across both sets.

## Source and disease labels coincide

Across the six blood sources in the paper's comparison, all 2,819 source-group labels are determined by project. The six project indicators have rank six. Adding the label leaves rank six. Any coefficient assigned to that label can be absorbed into the three corresponding project intercepts with identical fitted values. This design alone cannot separate an arbitrary source effect from a disease effect. It does not establish that any specific artifact occurred.

We retained zero rates, trained on four projects and tested one project from each side in all nine combinations. A model using only three fusion rates gave AUC .494 to .670. See `source.scores` for every AUC and balanced Brier score. Coverage and chromosome 9 alone transferred poorly. This diagnostic uses summary features and a different design from the published 117-variable random forest. It cannot adjudicate that classifier's performance. A mixed-label project and independently prepared samples would address the ambiguity.

## Replay

Run from the repository or extracted bundle root in a fresh Python 3.14 environment. The offline [demo](demo.html) needs no packages. The analysis requires six public processed source files, about 4 MB. Use a private cache. Source terms apply. The bundle contains code and aggregate scores only.

```sh
python -m pip install -r studies/telomere/fusions/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_fusions
python -m studies.telomere.fusions.replay ~/.cache/telobench-fusions --download
python -m studies.telomere.fusions.verify ~/.cache/telobench-fusions
```

Remove `--download` for offline replay. The main replay checks source hashes, plans, all reported scores and archived uncertainty at six decimals. The separate verifier uses the same source reader and a separate predictor construction, logistic solver, ridge solver and peer averaging matrix. Both paths use the same tree library. The demo shows the peer subset. Official rankings and the aging simulator's default dynamics are untouched.
