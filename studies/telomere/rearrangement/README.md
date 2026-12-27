# 20 splits. One study.

[Open the offline experiment](demo.html) · [Primary plan](PLAN.md) · [Original scores](results.json) · [Survival results](survival.json)

**An apparent survival improvement held in 20 reshuffles of 87 people with chronic lymphocytic leukemia (CLL). The same interaction helped in only 3 of 14 outside cancer groups.** The reshuffles reuse the same participants and events. The outside groups change the diseases as well as the population. These two checks answer different questions. We still lack a second CLL cohort with the required survival records to test this model.

The original chromosome damage test failed. The survival comparison in the demo is exploratory. We evaluated recorded outcomes retrospectively and could not verify all sample dates relative to the start of follow-up. This extension of the TeloBench forecasting code does not simulate telomerase activation or estimate the safety of an intervention. It leaves all official rankings unchanged.

## What exactly transferred?

For two people in the same group we compare survival times only if the earlier observation ended in death. We omit tied times. The models give a probability of the observed ordering. Confident mistakes incur larger penalties. We report reductions in average log loss as percentages, with positive values indicating improvement. Even odds incurs a loss of about 0.693. These are conditional order comparisons, with no absolute survival probability.

Both statistical models use age, sex, tumor purity, ploidy, breakpoint count, single-base substitution burden and telomeric DNA content from a tumor sample and its comparison sample. For the transfer check, sex is binary and the remaining inputs are centered ranks within the project and tumor group. The second model adds one product of tumor telomeric content rank and substitution burden rank. We fit both models from scratch, standardizing on the training people, with the same regularization strength of 0.3. Each needs an unlabelled batch to determine input ranks.

| Evaluation | People | Deaths | Separate terms | Plus product | Loss reduction, 95% resampling range |
|---|---:|---:|---:|---:|---:|
| Spanish CLL, original fold assignment | 87 | 29 | 0.595 | 0.577 | +2.94% [−3.43, +13.92] |
| Other cancers, models frozen in Spain | 1,065 | 431 | 0.759 | 0.778 | −2.54% [−7.15, +0.04] |

In Spain we held out the folds of **both** people in every pair. There are 1,638 comparable pairs, all sharing just 87 people. Refitting on each of 20 further fold assignments gave +0.47% to +3.89%. Changing the assignment measures sensitivity to splitting those people. Sampling different people gives much more uncertainty.

For external scoring we used all 87 Spanish cases to fit one model of each kind. We retained other primary project and histology groups with at least 30 cases, 10 deaths and the required inputs, giving every group equal weight. We neither trained nor selected coefficients on these 14 groups. Both models lost to even odds on average. The model with the product incurred 12.29% more error than even odds [3.75%, 23.93%]. Only US breast and US liver cancer groups beat both comparisons. Looking at just these groups after scoring provides no replication.

The external interaction result stayed negative at all three alternative penalties and with separate squared terms added to both models (−2.84%). In Spain we also tried products with seven other inputs, a substitution by comparison-sample product, and two individual squares. The original product looked strongest on the full clinical comparison. Its specificity in this small cohort did not imply generality. [Cross-disease plan](TRANSFER.md) · [Results by group](transfer.json) · [Post-scoring harmonization](MATCH.md) · [All 20 splits](match.json)

## How the question changed

1. **Genome structure.** Using the paired data previously examined for telomere reconstruction, we asked if tumor content helped predict structural disruption in the same sample. We trained on 460 UK tumors with observed structural variant counts and tested on 90 Spanish tumors with breakpoint counts. We then reversed direction. We estimated within-study percentiles because the assays count different things. A lower error cannot be interpreted as fewer mutations in a person.
2. **Survival in Spain.** The UK archive used here lacks linked individual survival times. In Spain, 87 of 90 people had known vital status. We asked whether the UK structural forecast ordered their survival and whether adding tumor content to a model fitted in Spain helped. The first check of the additional tumor measurement suggested an 8.80% reduction in log loss beyond clinical variables, genomic features, measured breakpoints and the comparison sample. That test used 313 within-fold pairs, with penalties selected on training people.
3. **Every comparable pair.** We then included all comparable pairs, holding out the two relevant folds and using a common fixed penalty. The 8.80% estimate became 2.17% [−4.38%, +11.86%]. Adding the UK forecast to the same reference gave just 0.30%. The interaction between tumor content and substitution burden gained 4.53% [−3.62%, +16.71%] against the additive model. This motivated the external test. [Robustness plan](ROBUSTNESS.md) · [Refits](robust.json)
4. **Common inputs.** The Spanish analysis had included disease stage and SBS9 features. For other diagnoses, we removed these inputs and ranked the continuous clinical covariates as well. After viewing the transfer results we repeated the Spanish test with precisely those shared inputs, giving the +2.94% estimate reported above. The demo uses that common specification throughout.

## Original test and alternatives

The background includes single-base substitution burden, mutation signature SBS9 fraction and its presence. The main reference additionally includes comparison-sample telomeric content. The candidate also includes tumor content. Each regression chooses a penalty in five source-only folds. Outcomes are centered midrank percentiles within each study. We evaluate rank reconstruction, with batch ranks fixed during resampling. No individual test outcomes enter predictors or model selection for transfer. The local within-study checks use one common target ranking across folds.

| Where tested | Tumor input vs reference, squared error reduction | Ordering before → after | Interaction vs separate terms |
|---|---:|---:|---:|
| Spain | −1.75% [−9.08, +5.59] | 57.25% → 55.01% | +0.24% |
| UK | +1.30% [−5.10, +6.57] | 54.71% → 55.56% | −3.29% |

Neither reached the 5% criterion. Reassigning tumor content within strata produced tail fractions of 0.977 in Spain and 0.007 in the UK. The directions reuse both studies and differ in the target measurement. Changing the UK telomere measurement method or using copy number alteration counts left the signs unchanged. Local refits with study-specific covariates gave −0.12% in Spain and +2.63% in the UK. The tumor-to-comparison ratio looked better than separate terms in both directions. Its post-scoring ranges included zero against every listed comparator.

## Sources and limits

* [Robbe et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9649442/) supplied UK measurements in Extended Data Fig. 8a and Tables S2, S3 and S26. The paired comparison specimen was saliva. Of 485 paired cases, 25 lacked structural variant counts. The local fit includes IGHV status and sequencing quality measures. We use SBS9 as a covariate. It cannot replace a direct subtype measurement.
* [Sieverling et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7002710/) supplied the Spanish and other tumor summary measurements in Supplementary Table 1. [PCAWG via UCSC Xena](https://pcawg.xenahubs.net/) supplies specimen and project fields, survival, clinical data, purity, ploidy and substitution signatures. The sum of signature exposures approximates substitution burden. Unique donor keys are required inside the PCAWG analysis. This project has examined some samples in other tests. We did not link people across publications.
* An [earlier CLL study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6737251/) found no clear baseline telomere difference by subsequent clonal evolution in its 65 paired cases. That is a distinct time-ordered question. The available measurement and mutation summaries here concern existing tumors. They do not measure within-person telomere attrition, polymerase fidelity or new cancer risk. The survival times can start before sampling. Censoring, sampling time, treatment, cell mixture, subtype and shared sequencing artifacts can affect results.
* The plans are local records. They have no independent registration. The follow-ups were motivated by earlier results, with no correction for multiple comparisons. We resampled participants within studies, using 2,000 draws for the structural comparison and 500 for the all-pair and cross-disease comparisons. We refitted each candidate and reference. The resampling ranges condition on the original ranks and group selection. The separate fixed UK survival ordering interval in survival.json resamples Spanish people only. We cannot infer clinical performance or validate a mechanism from these estimates.

## Reproduce

Use the offline demo without any network access. The full replay in a fresh Python 3.14 environment runs from the repository root.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_rearrangement
python -m studies.telomere.rearrangement.replay ~/.cache/telobench-rearrangement --download
```

Leave out --download for subsequent offline runs. Allow several minutes on one CPU. The script verifies public files in an external private cache, local plan digests, both original directions, all five aggregate JSON reports and the offline demo. A second calculation uses augmented least squares for both main structural comparisons and BFGS for the Spanish additive survival model. It checks central fits, while uncertainty is replayed by the original estimator. No individual records are bundled. Source terms apply separately.

The decisive next data would come from another CLL study with sample and follow-up dates, pretreatment measurements, genomic covariates and repeat telomere and mutation measurements on the same participants. A new result should beat the independently refitted additive and curved comparisons under a locked analysis in that cohort.
