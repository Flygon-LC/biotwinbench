# A link or a shift?

[Interactive comparison](demo.html) · [Original analysis plan](PLAN.md) · [Exploratory checks](SHIFT.md) · [Event results](results.json) · [Decomposition and assay results](shift.json)

**The proposed interaction failed the transfer test.** In one group, a model combining blood RNA signals for telomere protection and DNA copying reduced event-order log loss by 0.590% relative to refitting with the same signals entered separately. After we removed the term that multiplies the two individual deviations, the reduction was still 0.589%. The other group showed almost no improvement. Predictions of death order got worse in both groups.

This unranked TeloBench study adds a way to check what a simulator's interaction term is doing when a model moves between populations. The check tests whether a statistical forecast needs a product at the point of prediction. The training procedure still used the product. Similar scores do not imply identical predictions or establish absence of biological interaction.

## Which people and which events?

We used [CLLmap downloads](https://www.cllmap.org/downloads.html) and the [clinical timeline](https://www.cllmap.org/viz/swimmer-plot/) from [Knisbacher and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC10084830/). The authors already studied survival and published prognostic associations. The study is retrospective. Prior TeloBench analyses may share Spanish cases. We restricted ICGC to fitting. The two test cohorts are separate groups within the same publication. The plans record local decisions and have no external timestamp.

| Group | Use | People | FFS events | Deaths |
|---|---|---:|---:|---:|
| ICGC | Fit | 247 | 150 | 85 |
| DFCI | Test | 64 | 31 | 8 |
| GCLLSG | Test | 172 | 121 | 59 |

The source has 1,009 clinical records. We required untreated chronic lymphocytic leukemia at sampling, known age and IGHV status, positive follow-up, RNA and matching genomic, expression-class and methylation annotations. These three groups each had at least 50 eligible people. Specimen checks use the published reference-day blood sample annotations. The source's six redundant RNA profiles and one suspected alternative diagnosis did not enter this selection. We used only released study keys within CLLmap. We did not link anyone across publications.

Failure-free survival (FFS) starts at sampling. Events include first treatment under observation, progression for people sampled at trial entry, or death. Site differences in case mix, treatment, follow-up and event definition limit comparisons. Overall survival (OS) is time to death. Each endpoint has its own fitted model. We compare only pairs with different times and an observed earlier event. Earlier censoring gives no pair. Informative censoring could distort these results. The analysis estimates event order among comparable pairs, without forecasting absolute survival time.

## What improved?

Positive values mean less log loss. Each group and endpoint has its own refitted additive comparator trained in Spain. The two models use exactly the same measurements.

| Outcome and group | Change after adding the product | Paired 95% interval |
|---|---:|---:|
| FFS, DFCI | +0.004% | −1.11 to +1.03% |
| FFS, GCLLSG | +0.590% | −28.27 to +7.20% |
| OS, DFCI | −0.442% | −2.88 to +1.68% |
| OS, GCLLSG | −3.336% | −37.12 to +5.64% |

For FFS the full model also had to beat a background model with age, sex, IGHV status, selected mutation and deletion annotations, methylation class, estimated division history, cycling, repair and immune expression. Against this model the changes were −2.64% and +0.12%, both uncertain. Adding published expression clusters to both forecasts changed the product gains to +0.01% and +0.68%. These clusters were derived using study-wide analyses.

The product ranked 12th and 6th among 36 RNA and history products by FFS improvement. In 200 product-column shuffles within groups, 81 and 4 matched or exceeded the observed gains. These counts are diagnostics. Shuffling breaks the association of the product with the individual inputs and cannot distinguish a biological interaction from shifted linear effects. Changing the ridge penalty from 0.3 to 0.1 or 1 moved the German gain to +3.15% or −0.74%. Multiplying estimated past divisions by cycling also failed, with FFS changes of −0.38% and −0.25%.

## A direct check on the meaning of the product

After scoring, we saw that the median values of the two panels in GCLLSG were 3.01 and 3.62 Spanish standard deviations below the Spanish means. A site difference could reflect biology, processing or selection. Let x and y be the standardized signals, a and b their test-group means, u = x − a and v = y − b.

    xy = ab + bu + av + uv

The constant cancels when comparing two people. The middle terms simply change the two linear coefficients. We kept the trained coefficients and scaling fixed. One alternative removes uv, the other removes bu + av. The split depends on where we center the inputs. Both alternatives require an unlabeled group. Only the original primary model works without a test batch.

| FFS change against separately refitted inputs | DFCI | GCLLSG |
|---|---:|---:|
| Full product | +0.004% | +0.590% |
| Keep group-dependent linear terms only | −0.044% | +0.589% |
| Keep product of deviations only | +0.024% | −0.063% |
| Refit both models using within-site gene percentiles | +0.002% | +0.004% |

Adding uv back to the linear alternative reduced German error by 0.0011% with a 95% interval of −4.41% to +0.70%. This comparison has its own denominator. With OS the full model increased German loss by 3.34% and the linear alternative increased it by 3.51%. The exploratory intervals use a separate bootstrap seed. This decomposition can flag misleading interpretations of products without assigning a cause to the difference between sites.

## Could the expression panels recover an independent assay?

We also hid [epiCMIT](https://pmc.ncbi.nlm.nih.gov/articles/PMC8168619/), a DNA methylation measure associated with past cell divisions. Here it is an outcome measured at the same visit. We excluded all methylation features and published expression classes. Linear ridge with a fitted intercept predicted epiCMIT in units of the Spanish SD. We compared the variance of individual errors, equivalent up to a constant to mean squared error in differences across people. The archive also gives absolute MSE to expose site bias.

Adding the telomere and copying panels and TERT and TERC to clinical, genetic, immune, cycling and repair measurements reduced variance by 0.08% and 0.80%. Adding the product increased it by 0.05% and 0.18%. All four intervals spanned zero. The archive includes within-site ranks, absolute error and panel removal checks. This exploratory test reuses people and measurements from the event study.

## Implementation and limits

We use raw TPMs, log1p, gene standardization, equal averages within panels, and panel standardization. Continuous scales and the product scale come only from ICGC in the primary analysis. The shelterin panel uses TERF1, TERF2, POT1, TINF2 and ACD. The copying panel uses POLE, POLE2, POLD1, POLD2, POLD3 and POLD4. TERT and TERC are separate predictors. See [source mapping](sources.py) and [model definitions](../../../biotwinbench/simulators/telomere_divisions.py).

For each model we minimize mean logistic loss of event order plus 0.15 times the squared coefficient norm. Each of 500 bootstrap draws resamples people independently in each group. Pair weights are products of participant multiplicities. We refit coefficients and keep the measured scales and group means fixed. Intervals are percentile ranges conditional on these cohorts, preprocessing and choices. No correction for multiple comparisons. The archive always lists DFCI first and GCLLSG second. Each change lists point, lower and upper values. Event scores list loss and concordance. Assay scores list error variance and MSE.

RNA abundance does not measure telomerase activity, telomere length or copying fidelity. These people already had leukemia. This study cannot establish cancer incidence, the effects of activating telomerase, treatment safety or whole-body aging. A stronger test needs paired direct assays, repeated measurements, a common follow-up definition and independent sites with harmonized calibration.

## Reproduce

From the repository root or extracted package, use Python 3.14 with NumPy 2.5.4 and SciPy 1.18.1. The five public source files use about 80 MB. Respect the original source terms and use a private directory outside the project.

```sh
python -m unittest tests.test_telo_divisions
python studies/telomere/divisions/replay.py ~/.cache/telobench-divisions --download
```

Omit `--download` for offline replay with cached inputs. The script verifies hashes, checks sample timing, repeats both sets of participant refits, verifies every archived number, independently checks the solver with explicit pair differences, reconstructs the linear alternative by changing two slopes, and verifies the offline demo. The package contains code and aggregates only. The official leaderboard remains frozen.
