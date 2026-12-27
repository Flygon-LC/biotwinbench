# Does a link between telomere protection and DNA copying help predict lung disease?

[Interactive results](demo.html) · [Blood plan](PLAN.md) · [Lung plan](LUNG.md) · [Follow-up checks](CHECKS.md)

**The proposed interaction failed our test.** The full blood model beat age and sex in two groups of people with idiopathic pulmonary fibrosis. Almost none of that apparent advantage came from combining the two signals. A simpler immune and cell-cycle model performed better in both groups.

This research extension predicts the order of observed events from RNA measurements. It measures expression of genes associated with shelterin and replication polymerases. It does not measure telomere length, telomerase activity, DNA copying errors or cancer risk. Nothing here establishes causation, an intervention or a validated whole-body simulator. Official BioTwinBench scores are unchanged.

## Which comparison matters?

We trained on [GSE28042](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE28042), 75 people with 43 events. We compared pairs of people when the earlier observation ended in an event and times differed. The forecast assigns a probability to who had the event first. Confident mistakes incur higher log loss. Below, a positive number means less log loss for the full model. Each comparator was fitted and tuned separately in the same training cohort.

| Full model compared with | Death or transplant | Death or lung decline |
|---|---:|---:|
| Test participants, events, comparable pairs | 45, 15, 515 | 57, 34, 1,146 |
| Age and sex | +10.76% | +7.45% |
| Age, sex, immune and cycling panels | −12.82% | −3.08% |
| All seven panels entered separately with age and sex | +0.71% | +0.11% |
| 95% range for that last comparison, including refits | −14.95% to +7.12% | −6.96% to +7.99% |

The last comparison isolates the shelterin × polymerase product. Neither estimate reached the planned 2% threshold. After shuffling just the alignment used for that product, the empirical tail fractions were 0.192 and 0.330. The product ranked second and sixth of 21 pairwise interactions. Omitting individual genes reversed its apparent benefit. Adding the product to a flexible model with every other quadratic term improved loss by just 0.086% and 0.010%. Training in the smaller cohort and predicting the larger one increased loss by 2.09%. Pooling both training groups increased loss by 1.44% on the third cohort. [All scores and failures](results.json)

[Group one](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE27957) comes from the same study as training. The four T cell genes were identified using these cohorts, which favors the immune control. The separate [whole-blood study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93606) uses a different outcome, death or a greater than 10% decline in forced vital capacity over six months. We used only baseline specimens. Its design text lists 2 for no event, but observed baseline records use 0 and 1. We treated 1 as event and 0 as censored. Interpret this result separately. Censoring and selection can change which pairs we can compare.

## Do the blood signals travel?

* **Different tissues in different people.** In [GSE70866](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70866) we applied the immune and cell-cycle weights learned in blood to lung lavage RNA. We then combined that score with age, sex and GAP disease severity in Freiburg (62 people). Against the same clinical inputs alone, death-ordering loss increased by 0.17% in Siena (50 people) and 0.79% in Leuven (64 people). This failed the planned transfer test. The samples cannot establish communication between organs within an individual. [Lung results](lung.json)
* **A stronger comparison changed the interpretation.** Refitting the three RNA weights in lung samples improved loss by 9.03% and 6.11% versus the full clinical model, but only 0.87% and 0.28% versus GAP alone. A model fitted with six previously reported markers plus the clinical inputs beat the clinical model by 16.48% and 23.33%. Adding shelterin, polymerase and their product to that model increased loss by 7.26% and 4.11%. The product alone recovered some of the loss from including the two panels separately. The resampling ranges include zero. These comparisons were chosen after seeing earlier results. The [marker list](https://cdn.amegroups.cn/journals/pbpc/files/journals/2/articles/63572/public/63572-PB3-5355-R1.pdf#page=4) came from work on [these cohorts](https://pubmed.ncbi.nlm.nih.gov/30141961/). We refitted coefficients, so this does not independently validate the published model. [Exploratory results](checks.json)
* **Time in the same people.** For 56 participants with complete measurements in [COMET](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132607), we applied the blood model's RNA coefficients unchanged. The change in score over four months correctly ordered 47.0% of comparable pairs for subsequent decline in forced vital capacity (95% range 38.8–55.5%) and 47.0% for gas transfer (37.5–56.3%) from month four to twelve. The corresponding baseline forecasts for decline over the full year were 44.2% and 54.6%. All four had higher log loss than even odds. COMET outcomes have been studied before in this project. [Longitudinal results](comet.json)

## Interpretation and replay

These are retrospective tests with public outcomes and local plan hashes. They have no independent registration. Each cohort supplies its own batch of unlabelled inputs to compute ranks, including for validation. This prevents using the result directly for a new single patient. The order metric cannot estimate an absolute probability of disease progression. The blood comparison uses 2,000 test-only resamples and 500 paired training and test resamples with refitting and penalty selection. We resample people, retaining the initial ranks and fold assignments. The percentile ranges describe sampling variation under those choices. They do not cover study selection or multiple testing. No participant matching was attempted across studies.

The next informative test needs measurements of telomere length or attrition, a measure of mutation burden and later function in the same people. The comparison should include measurement repeatability, prior function, age, immune composition and a refitted model with both molecular inputs entered separately.

Open [demo.html](demo.html) locally. It uses aggregate results and requires no network. For the complete replay from the repository root, use Python 3.14 in a fresh environment.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1
python -m unittest tests.test_telo_respiratory
python -m studies.telomere.respiratory.replay ~/.cache/telobench-respiratory --download
```

Allow about 550 MB of local storage and several minutes. Keep the source files outside the checkout in a private cache. Use --inputs-only for a shorter source and matching check. Omit --download for an offline rerun from verified files. File hashes cover the study matrices and the relevant platform annotations. The replay rebuilds all four JSON reports, checks both main comparisons with a separate optimizer and pair enumeration at the selected penalties, then verifies the demo. Source terms apply separately. Only aggregate outputs are included.
