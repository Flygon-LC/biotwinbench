# TeloBench · Can age explain the donor–recipient gap?

[Interactive demo](demo.html) · [Mathematical bound](PROOF.md) · [All results](results.json) · [Simulator and controls](../../../biotwinbench/simulators/telomere_relay.py) · [Original plan](PLAN.md)

**A small correction for donor or recipient status improved estimates of blood telomere length beyond age alone. A regression that learned the group difference performed better in the study with linked ages.** The correction offers little evidence about which individual within either group will have a shorter reading.

The reusable result is a way to test an age model when a paper publishes the ages and the outcome pairs in separate charts. We can bound the held-out improvement without linking any age to a specific measurement. In one study of 42 sibling pairs, the improvement over a refitted line is at least **2.32% in mean squared error for every assignment of the plotted integer ages**. Allow a change in slope at 60 and the floor falls to 0.21%. A quadratic curve leaves the sign open.

This is retrospective research. We developed that calculation after the original unit-label comparison failed. Its result concerns a group difference already described in the literature. The long-term studies sampled donors and recipients at follow-up. Measured age, assay, cell mixture, relatedness, treatment, survival and selection all matter. These results do not demonstrate a mechanism, a clinical benefit, slower aging, safe telomerase activation or a relationship to DNA polymerase errors. All existing benchmark scores stay frozen.

## What happens when the comparison knows who donated?

[Lai et al.](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2022.966301/full) reported a mean 0.52 kb difference between a pre-transplant donor reading and recipient blood roughly three months later. We used the reported donor mean of 7.4 kb and subtracted the paired difference to obtain 6.88. That is a derived value. The paper prints 6.8 as the rounded recipient mean. Our illustrative half-gap is 0.52 / (7.40 + 6.88), approximately 3.64% of a study's training mean. We subtract this adjustment for donors and add it for recipients before fitting the common age trend, then reverse those operations when predicting.

We exclude both members of a pair at once. Every model used in these comparisons refits on the remainder. Each person carries equal weight. The adjusted prediction changes group means on a local assay scale. Its coefficient is a cross-assay hypothesis.

| Sample and comparison | Change in mean squared error with correction |
|---|---:|
| Swiss granulocytes, 42 pairs, linear age | At least 2.32% lower |
| Swiss, linear age after any one pair removed | At least 1.67% lower |
| Swiss, separate means learned for donors and recipients, no age in either fit | 7.13% higher |
| Long-term lymphocytes, 30 pairs, linear age | 15.01% lower |
| Same 30, freely refitted decreasing age curve | 17.68% lower |
| Same 30, age and sex ridge | 14.46% lower |
| Same 30, linear age and learned role offset | 2.71% higher |
| Liver cells, 12 pairs, linear age | 1.67% lower |

* **Swiss blood.** In [Boettcher et al., Figures 2B and 6A](https://www.blutspendezurich.ch/fileadmin/downloads/Wissenschaft/Publikationen/2020/2020_BoettcherWilkSinger_et_al_Blood_2020.pdf), 37 of 42 recipients had shorter readings 10–32 years after transplantation. Mean donor minus recipient was 0.195 T/S (paired bootstrap range 0.135 to 0.254). The measurement is a relative PCR ratio. We compared the printed pooled and separate age distributions and checked each set of plotted square markers against the endpoints of the connecting lines. Average ages differed by about 0.81 years. The two marginals suffice for a lower bound, with no assumptions about which person had which age. They do not identify the exact change. The first two rows are conditional arithmetic, **not confidence intervals**. The separate-means comparison needs no ages. Its 95% resampling range is 0.88% to 15.77% higher error for the fixed correction.
* **Long-term blood.** [Khan et al., Table 1 and Supplemental Table 2](https://haematologica.org/article/view/14602) report total lymphocyte Flow-FISH length in kb in 30 related pairs. The unadjusted line, fixed adjustment and learned offset gave 0.628, 0.534 and 0.520 kb². After subtracting each group's average held-out prediction error retrospectively, the 15.01% reduction shrank to 2.04%. That centering is a diagnostic using the outcomes. It cannot be used for a new prediction. The curves constrained to be flat or decreasing gave 95% bootstrap ranges of 7.1–23.8% lower error for the line and 6.9–25.1% lower for the flexible fit. With sex added, the ridge comparison gave 6.4–23.8% lower error. The version that also learned the group offset beat the corresponding fixed version by a small, unresolved margin.
* **Age and source sensitivity.** The initial analysis derived follow-up age as age at transplant plus elapsed years. Twelve printed donor ages at sampling differ by one year. We retained both analyses and show recorded ages above. With derived ages, the linear and flexible reductions were 14.86% and 15.09%. Four pairs had table or chart discrepancies in the prior blood study. Excluding all four gave a 15.86% linear reduction using recorded ages. A learned offset still beat the correction. This reuses an earlier TeloBench cohort.
* **Liver.** [Table 1 in the pediatric liver study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0093749#pone-0093749-t001) shows parent or stepparent donors and child recipients. One is explicitly a stepfather, so the assumption of universal relatedness in the extension plan is incorrect. Both biopsies occurred at follow-up, more than five years after transplant. Recipient age is a poor proxy for the age of donated tissue. With a decreasing slope constraint the correction actually raised error 1.16% against a line. The flexible reduction was 5.41% with a range crossing zero.

The [pooled monotone comparison](SHIFT.md) and [held-out extension](PRESS.md) answer different questions. See the [derivation and failure cases](PROOF.md) for the distinction. A common bias between donor and recipient assays could also shift the two means.

## Does the actual donor reading help?

A separate [extension](ORGAN.md) tests a numerical link between the two members of each pair. We used 0.80, the correlation reported by Lai for qPCR, to multiply the donor deviation in standard-deviation units, then converted to recipient units. Only training pairs supplied the local means and scales. In the age-adjusted version, we first refit ridge models of donor and recipient readings on both ages at donation, time elapsed and both sex indicators. We use the residual SDs to scale the adjustment. The recipient outcome is the sole target in this test.

| Held-out recipient RMSE | Swiss T/S | Blood kb | Liver NTCR |
|---|---:|---:|---:|
| Training mean | 0.219 | 0.706 | 0.283 |
| Fitted line on donor | 0.149 | 0.563 | 0.202 |
| Fitted quadratic on donor | 0.159 | 0.522 | 0.295 |
| Standardized multiplier 0.80 | 0.147 | 0.566 | 0.199 |
| Demographics and time | unavailable | 0.624 | 0.263 |
| Demographics and time plus donor, refitted | unavailable | 0.598 | 0.169 |
| Adjusted multiplier 0.80 | unavailable | 0.644 | 0.167 |

**The original link tests failed.** In liver, the adjusted multiplier reduced RMSE by 36.5% against demographics. All single deletions retained the direction, but the bootstrap ran from 94.4% worse to 66.8% better. Six of 64 assignments swapping readings between adjacent donor ages gave at least the refitted improvement. The multiplier gained only 1.2% against a refitted donor term and lost 3.2% against demographics in the blood study. Its refitted counterpart in blood had 22,618 of 32,768 assignments as good or better. Adjacent age gaps reached 13 years. Swaps are diagnostic and do not condition exactly on age, sex and time. The anonymous Swiss charts even allow opposite signs after linear age adjustment.

The liver table gives mean donor and graft normalized fluorescence ratios (NTCR) of 0.860 and 0.797. The article text reports 0.82 and 0.78. We used the printed pairs, which reproduce the reported slope 0.62, intercept 0.26 and correlation 0.765. No outcome-defined group enters the fit.

## Same recipient, two cord blood units

[Ashbridge et al., Figure 1A](https://pmc.ncbi.nlm.nih.gov/articles/PMC4466009/) show nine recipients with sustained dominance by one of two units. Both lengths were measured at thaw on the transplant day. We held out each recipient. The first model sees the unordered pair through its mean and absolute gap. The second adds the signed half-gap using the dominant label. After day 28 both also see the day-28 reading. The label depends on post-transplant observations. This reconstructs a measurement conditional on dominance, and cannot predict engraftment.

| Target | Pairs | Unordered RMSE, kb | Add label | Strongest role-free comparison | Assignments as good or better |
|---|---:|---:|---:|---:|---:|
| Day 28 | 9 | 1.848 | 2.037 | 1.535 training mean | 350/512 |
| Day 100 | 9 | 2.337 | 2.192 | 1.664 copy day 28 | 112/512 |
| Day 180 | 7 | 1.269 | 1.291 | 1.091 training mean | 36/128 |
| Day 365 | 6 | 1.131 | 1.434 | 0.928 refitted day 28 | 50/64 |

No comparison passed the [original criteria](PLAN.md). A ridge given just the dominant measurement reached 1.506 on day 28. This is close to the training mean control. The alternative high-dose ordering got 2.174. The day-100 reduction of 6.2% against the unordered fit reversed on single omissions. The 95% range spanned 49.2% worse to 52.6% better. The four horizons overlap.

The paper reports an 8.84 kb mean for the eleven dominant units, difficult to reconcile with the subgroup summaries if those refer to the same readings. Even conservative bounds on their medians and minima would imply at least 9.23 kb. The nine plotted dominant bars in A average about 9.78 kb. We used the figure alone. Separate publisher resolutions disagree by up to 0.17 kb for individual bars and agree on the direction of all four comparisons. They are two renderings of the same evidence. Thin whiskers, survival selection, dominance classification and missing visits limit interpretation. No mixed stack was read as a unit-specific length.

## A check against technical differences

[Notaro et al., Figure 3B](https://pmc.ncbi.nlm.nih.gov/articles/PMC28384/) separately plot chromosome 7q differences for 11 transplant pairs and 14 duplicate DNA marks. A fixed 520 bp gap reduced RMSE from 824 to 436 bp on the transplant pairs. Learning the average from the other pairs gave 421 bp. Setting the single difference under 321 bp to zero kept the same order. On the duplicates the fixed gap raised error from 113 to 445 bp even assigning all differences a favorable sign. The [digitization check](CHROMOSOME.md) retained the direction against zero even with 25 bp uncertainty. This comparison does not estimate technical bias in other studies.

## Reproduce

Run from the project or extracted bundle root. The pinned environment was tested with Python 3.14 on Linux. The first fetch uses the publishers' public endpoints. A failed download or checksum stops the replay. Place matching source files in the same private cache for subsequent offline runs. The standalone bundle contains no individual rows or publisher figures.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/relay/requirements.txt
python -m unittest tests.test_telo_relay
python -m studies.telomere.relay.verify "$HOME/.cache/telobench-donor-gap" --fetch
python -m studies.telomere.relay.verify "$HOME/.cache/telobench-donor-gap"
python -m studies.telomere.relay.package "$HOME/TeloBench-donor-gap.zip"
```

Use a cache outside the checkout with permissions 0700. Source URLs and hashes are in [sources.py](sources.py). The [replay](replay.py) checks the five local plan digests and recomputes the [aggregate archive](results.json). Plans document analysis order and may reflect prior knowledge. They are not independent registrations. The age bases with extra terms are post-score sensitivities. Ridge uses summed squared residuals and a unit penalty on training-standardized slopes. Resampling uses 4,000 whole-pair bootstrap draws with refitting, keeping all copies of a held-out pair out of training, conditional on at least three distinct pairs. Ranges are percentile summaries. They omit uncertainty in source coefficients and selection, and have no multiplicity adjustment. The Swiss assignment bound has a different interpretation. There was no new recruitment, prospective blinding or restricted-data access.
