# Does blood telomere length help forecast later function?

[Open the offline comparison](demo.html) · [Model](../../../biotwinbench/simulators/telomere_continuity.py) · [Rebuild from public sources](#reproduce-the-study)

**We found a lead in one Swedish study. It needs a new site.** Adding baseline blood telomere length to age, cognitive status and motor stage reduced three-year dementia forecast error by 10.5% in the main analysis. The 95% range ran from an 8.1% loss to a 30.4% gain. A separate group in the same study looked more convincing until we tested simpler comparisons and missing outcomes.

An independent UK study found an association in the opposite direction. The Swedish and UK reports were known when we chose the question. This retrospective work cannot identify a cause of cognitive change, guide care, or support interventions in telomere maintenance. The official benchmark is unchanged.

## What the model could see at diagnosis

[Degerman et al., NYPUM](https://doi.org/10.1371/journal.pone.0113387) followed people in Sweden with newly diagnosed parkinsonism. We used [Supplementary Table S1](https://doi.org/10.1371/journal.pone.0113387.s001). The assay measures a relative blood DNA signal. It does not measure brain telomeres, telomerase activity or polymerase fidelity. The final diagnosis defines each group retrospectively. It is never a predictor. We knew the paper's results, including its analysis of progressive supranuclear palsy (PSP), before fitting.

Logistic regressions used age in whole years, baseline cognitive status and Hoehn and Yahr motor stage. The linked model added one continuous relative telomere measurement. Each training fold recalculated all means and standard deviations, then minimized summed negative log likelihood plus the sum of squared standardized slopes, with a free intercept. We used unweighted people, each held out once in five folds. We report the Brier score, the mean of squared differences between probabilities and outcomes. Lower is better. Gain equals 100 times one minus the ratio of linked to comparison error. The scores are neither percent accuracy nor a fraction of aging explained.

| Parkinson’s disease group | People | Comparison | With blood | Error reduction and 95% range |
| --- | ---: | ---: | ---: | ---: |
| Three-year dementia flag, main test | 124 | 0.1106 | 0.0990 | +10.5% [−8.1, +30.4] |
| Observed three-year status only | 118 | 0.1181 | 0.1023 | +13.4% [−3.6, +30.8] |
| Motor stage ≥3 at year three | 115 | 0.1204 | 0.1260 | −4.6% [−17.6, +2.5] |
| Three-year cognition forecast from year one | 105 | 0.0849 | 0.0829 | +2.3% [−13.3, +22.1] |
| Observed five-year cognitive status, exploratory | 107 | 0.1449 | 0.1287 | +11.2% [−2.7, +25.5] |

The 20 dementia events are unchanged when we remove the six missing three-year assessments counted as negative by the supplied flag. In fixed folds the main gain survived all 64 binary assignments of the missing outcomes, ranging from 4.7% to 11.8%, and all 124 single-person omissions. Including age curvature and pairwise clinical interactions gave +9.1% [−9.7, +28.1]. All 50 partitions favored the extra blood reading for the flag. All 50 disfavored it for motor status. These are repeated splits of the same people. Motor status includes people already above the threshold.

The one-year comparison excludes dementia already present by that visit. Both models use the earlier clinical measures and their updates. The linked model adds the mean of the two blood readings. On these same 105 people the gain with only baseline information was +2.7%. With updated clinical information the first assay alone gave +3.1%, the second −2.7% and two separate coefficients −0.01%. Attrition and eligibility matter when comparing the one-year and baseline results.

## A test on other diagnoses

After scoring the main comparison we fitted both models on 118 people with observed outcomes in the Parkinson’s disease group. No new fit or calibration was allowed on 25 other people with PSP or multiple system atrophy. These 25 came from the same study. Five had dementia at three years. All five came from the group whose association was described in the paper.

| Comparison trained on 118 people | Comparison Brier | Same full model | Error reduction and 95% range |
| --- | ---: | ---: | ---: |
| Clinical history | 0.1705 | 0.1420 | +16.7% [+1.3, +41.0] |
| Age and cognitive status | 0.1628 | 0.1420 | +12.8% [−23.3, +45.5] |
| Training group event rate | 0.1609 | 0.1420 | +11.8% [−87.6, +54.2] |

The first row isolates the added blood measurement. The next two rows hold the full model fixed and compare it to simpler alternatives identified after scoring. Both simpler alternatives beat the original clinical comparison. The gain over those alternatives remains uncertain.

* The linked model's Brier score fell mainly because errors varied less across people. Centered squared error fell from 0.1686 to 0.1408 and mean overprediction from 0.0430 to 0.0351. AUC rose from 0.625 to 0.700. Log loss fell from 0.538 to 0.461.
* The 16.7% gain survived all 300 two-person omissions, with a minimum of 7.9%. The five additional people without recorded three-year outcomes matter. Across all 32 possible binary completions, two erased the gain. Its range was −0.85% to +23.95%. This bounds that one missingness problem only.
* Keeping outcomes and models fixed, we formed pairs inside diagnosis and starting cognitive status by adjacent clinical-only probabilities. For odd groups we left out the person giving the lowest total within-pair separation. Median separation was 0.029, with at least one above 0.20. Of all 4,096 assignments of blood measurements within 12 pairs, 131 tied or improved on the original error. Only five pairs differed in outcome. The original assignment is included. These are approximate matches and the count is a specificity diagnostic, without a randomization assumption.
* Refit both models with expanded clinical terms and the estimated gain was 17.2%. Changing the target to observed year-three motor status in 17 people yielded +0.03%. At five years only 13 cognitive assessments were available and the gain was 7.4%. Small groups, exploratory choices and repeated outcomes limit comparisons.

[ICICLE-PD in the UK](https://pmc.ncbi.nlm.nih.gov/articles/PMC7029330/) reported **shorter** baseline telomeres in those developing dementia. NYPUM found **longer** ones. These published associations have different settings and adjustments. The UK report cannot supply an external score for our joint model. A larger [UK Biobank analysis, Figure 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10496649/#F3) of a different population reported that adding length changed AUC from 0.781 to 0.785 (p = 0.330). We used published comparisons only and accessed no restricted records.

## Predicting an assay before a third visit

The simulator treats two measurements A and B as a stable personal level plus equally variable, independent noise. It estimates repeatability r from the first two readings of everyone with both, including people who never returned. We clip 2 cov(A,B) / (var(A) + var(B)) to [0,1]. With M the second-wave mean, forecast M + 2r/(1+r) × ((A+B)/2 − M). The matched simpler rule uses M + r × (B − M). Both estimate calibration from histories of the population being forecast. They require access to that batch. Neither sees third measurements in fitting. They do not model actual time gaps or new lab shifts.

| Study and sample type | Histories | Third readings | r | Gain vs copy B | Gain vs simpler rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| NYPUM, blood | 115 | 94 | 0.676 | +17.4% | +12.8% |
| Panelli, blood | 45 | 34 | 0.609 | +45.3% | +18.1% |
| Prague, blood | 96 | 49 | 0.726 | +21.7% | −4.8% |
| BEE, saliva | 67 | 45 | 0.113 | +42.9% | +3.1% |
| SATSA, blood | 440 | 303 | 0.369 | −1.7% | −8.4% |
| Equal study weights | 763 | 525 | — | +25.1% [+10.0, +34.3] | +4.2% [−4.4, +11.1] |

This exploratory simulator also improved over the raw two-visit average by 13.2% [5.1, 20.6]. Centering each earlier reading by its own wave mean gave a 6.3% [−2.2, +12.5] gain over the simpler rule. In SATSA the main two-reading forecast lost to the simpler rule by 8.4% [0.9, 17.8]. A shorter or longer interval, different laboratory, survival or a changing population could all affect how much an earlier reading helps.

### If other people's third visits are available

Our initial comparison calibrated an intercept and slope on the two-reading average inside each study. Each forecast omitted the entire person or twin family. The comparison refitted the same model on B alone. In the two main panels, NYPUM gave +15.3% [−5.3, +32.3] and Panelli +18.7% [−10.8, +43.8]. Both failed the planned test. Their correctly paired results beat nearly all swaps of earlier measurements inside groups of about five people with similar recent readings. Only 2 and 60 of 1,999 shuffles respectively did at least as well. Assignment is observational. The low counts do not prove that biology drove the forecasts.

Using the same comparison, Prague gave +16.0% [−11.2, +36.3], BEE +1.5% [−35.2, +24.7] and SATSA −16.8% [−32.9, −5.8]. Across the five studies the equal-weight gain was +6.9% [−5.8, +15.5]. The average lost 1.1% against fitting both readings freely. Restricting to the three short blood series gave +16.7% [0.7, 28.4] over B and +5.6% [−15.7, +14.7] over whichever single reading did better in each sample. This restriction was chosen after seeing the results. The better-single comparison uses outcomes to select the stronger comparator.

The average ignores visit order. After randomly exchanging A and B within people, a free two-coefficient fit matched or beat its correctly ordered error in 177 of 999 shuffles in NYPUM, 538 in Panelli, 487 in Prague, 260 in BEE and zero in SATSA. Earlier readings can dilute a later one. They can also help by reducing noise without revealing an individual's rate of change.

## Data and uncertainty

* [NYPUM](https://doi.org/10.1371/journal.pone.0113387.s001) provides all 198 rows, including 136 in the final Parkinson’s disease group. We use diagnosis, 12 and 24 months for the assay test. The table contains 740 numeric ratios. The paper describes 758 blood collections. Visit counts and rounded means for Parkinson’s disease match Table 2. Age adjustment raised the two-reading estimate to 17.3% [−2.1, +33.0]. With the same predictors, third and fifth year estimates were +14.6% and −7.8% with only 71 and 38 complete triples.
* [Panelli et al.](https://doi.org/10.1186/s12884-022-04693-0) released a [workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC9063069.1/12884_2022_4693_MOESM1_ESM.xlsx) with 60 rows. Our full-supplement analysis includes everyone with measurements in all three pregnancy and delivery windows. The paper's restricted 46-person sample cannot be identified completely. We never treated third-window codes as elapsed weeks. Limiting to 27 complete rows marked free of gestational diabetes gave +12.3% [−15.9, +39.7] against the refitted latest reading.
* [Tomasova et al.](https://doi.org/10.3389/fonc.2022.962929) released [Table S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC9530927.1/Table_1.pdf). We read only assay columns. The first four visits match the 478 measurements in the paper. The table has 13 later readings. We used diagnosis, six and twelve months. A sensitivity using 6, 12 and 18 months gave +12.1% [−19.2, +42.3] in 31 people with six shared across windows. Treatment and measurement conditions change over time.
* [Etzel et al., BEE](https://doi.org/10.6084/m9.figshare.30005287.v1) uses three saliva windows labeled T0, T6 and T36 in the file. We treated each row with positive absolute lengths as one person. We used the file as released, including 96 rows with at least two positive lengths across any pair of visits. The paper describes 80 repeat participants.
* [Li et al., SATSA](https://elifesciences.org/articles/51507) provides [Supplement 2](https://pmc-oa-opendata.s3.amazonaws.com/PMC7012595.1/elife-51507-supp2.xlsx). We took the first three available positive blood ratios, with unequal gaps, and kept the 216 returning families intact. BEE and SATSA were used previously for other questions. Here we use the raw scale within each laboratory.

Ranges use the 2.5th and 97.5th percentiles of 2,000 paired bootstrap refits. All copies of a person stay together and Swedish twins move as families. Within Parkinson’s disease, fold assignment stays fixed. Transfer resamples source and target separately. Study averages retain all included studies with independent resampling within each, so the intervals omit study-selection uncertainty. The joint script uses separate seeds from the individual checks. No adjustment covers the many analyses, known literature or selection of these studies.

## Reproduce the study

From the repository root or extracted bundle, use Python 3.14 and the pinned packages. Choose a private cache outside the repository. Only the first replay needs network access for the five public supplements. Source files stay in the cache. No credentials, model API or individual predictions are required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r studies/telomere/continuity/requirements.txt
.venv/bin/python -m unittest tests.test_telo_continuity
.venv/bin/python -m studies.telomere.continuity.verify "$HOME/.cache/telobench-blood" --fetch
.venv/bin/python -m studies.telomere.continuity.verify "$HOME/.cache/telobench-blood"
```

[Initial choices](PLAN.md) · [Primary results](results.json) · [Extensions](STRESS.md) · [Sensitivity results](stress.json) · [Matched tests](TRANSFER.md) · [Transfer results](transfer.json) · [Prague plan](THIRD.md) · [Prague results](third.json) · [History-only forecasts](JOINT.md) · [Joint results](joint.json). Local digests detect changes to these analysis notes. They are not external timestamps. To regenerate the page run `python -m studies.telomere.continuity.view`. To create the standalone code and demo archive run `python -m studies.telomere.continuity.package replay.zip`.
