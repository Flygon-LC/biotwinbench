# Can a telomere association travel across studies?

[Open the research demo](demo.html) · [UK results](organs.json) · [US results](hospitals.json) · [Stronger controls](stress.json) · [Cancer tests](extension.json)

We can estimate **which diagnoses will show stronger or weaker associations with blood telomere length in another study**. We cannot infer who will get sick. This is a retrospective validation tool for the simulator. The new module learns relationships between published effect estimates. It does not simulate cell replication, directly measure organ connections or change a leaderboard score.

## The test

Suppose we hide every respiratory result in a UK paper. We let a regression learn from the other categories how US estimates relate to UK estimates. It then predicts the missing UK associations. We rotate through every category. We fit the comparison model again each time, using exactly the same training outcomes and removing the source under test.

Every comparison below adds the disease-specific **All of Us estimated blood telomere association**. We use the coefficient for the matching diagnosis, never the identities or records of participants.

| Destination | What the model already knew | Reduction in squared error | After separate penalty selection | With a genetic score in the baseline |
|---|---|---:|---:|---:|
| UK Biobank, 62 conditions | Case counts and sex restriction | 46.3% [17.5, 57.9] | 43.8% | 28.8% [−5.6, 45.1] |
| Vanderbilt BioVU, 1,006 codes | Marshfield estimate and study characteristics | 29.5% [15.0, 42.5] | 19.1% | 24.8% [10.9, 37.7] |
| Marshfield PMRP, same 1,006 codes | Vanderbilt estimate and study characteristics | 6.5% [0.3, 12.5] | 7.5% | 3.7% [−1.3, 8.1] |

Brackets show the middle 95% of 5,000 paired category resamples with full refitting at the fixed penalty. These are descriptive robustness ranges. Only **Vanderbilt** retains a clearly positive range with the genetic score included. Both hospital tests share the same codes and use the other hospital as a predictor. These are neither independent replications nor three equal experiments. US hospitals measured recorded diagnoses. UK data included later hospital and death records.

### What can explain the gain?

* The UK model helped in six of nine groups. Respiratory error fell about 90%. Cardiovascular, musculoskeletal and endocrine errors rose about 21%, 40% and 86%. Refitting without the five most helpful diagnoses still reduced overall error by 35.8%. Comparing within categories after subtracting mean errors gave 34.4%.
* The two hospital gains survived reassigning penalties separately. For one code per integer family, Vanderbilt gained 36.5% and Marshfield only 1.8%. When we included rare codes the gains fell to 23.7% and 3.3%. Copying All of Us coefficients without fitting a mapping did slightly worse than zero at Vanderbilt. Excluding all previous UK matches still gave 28.1% and 5.8%.
* In each main comparison, none of 9,999 shuffles of source effects among diagnoses in the same category did as well. This checks whether matching the diagnosis matters. Codes are related, and the shuffle breaks dependencies with nuisance variables too. It cannot identify why a match helps.
* Adding published cell-proliferation flags to the UK baseline left a 39.8% gain [11.9, 50.5]. Removing the four flagged conditions and adjusting for genetics and uncertainty left 26.8% [−8.5, 45.3]. Adding all three US measured estimates together to a UK control with case counts, uncertainties, genetic score, sex restriction and proliferation flags gave 15.9% [−26.6, 45.0]. This stronger test remains unresolved.
* Shared selection, diagnostic coding, disease severity, inflammation, smoking, treatment and measurement error could all contribute. Earlier disease can affect measured blood. A score for inherited variation is a different quantity from measured length. No comparison identifies causal direction, enzyme activity, error rates during DNA copying, safety of telomerase activation or effects on lifespan.

## The cancer question came first

1. [Original plan](PLAN.md) and [estimates](results.json). The pooled Korean genetic pattern agreed with UK genetic estimates across 11 cancers (rank correlation 0.836) and US genetic score estimates across 13 (0.784). The primary measured comparisons failed. Rank agreement was 0.564 for later UK events and 0.352 for US diagnoses. The US adjusted fit on 13 sites increased error by 19.6%. UK Table 11 labels C33 alone as lung. We kept this row out of the main comparison because it omits C34. See the [previous comparison](../populations/README.md) for shared references and limits.
2. [Seven new sites](EXTENSION.md) and [estimates](extension.json). After seeing the first test, we trained on the 11 matched sites and held seven others out together. All of Us improved UK error over counts and sex restriction by 57.3% [22.6, 79.5] on fixed predictions. A source-only model improved over the training mean by 36.7% [3.0, 73.7]. The testicular estimate was a major miss. Spearman correlation was 0.667 with one-sided exact tail 0.058, above the 0.025 target. **No comparison met the entire seven-site standard.** The subsequent disease tests do not reverse that failure.
3. [Other diseases](ORGANS.md) and [two further US cohorts](HOSPITALS.md) were successive extensions. Both passed their own locally specified criteria. These were sequential, exploratory analyses of public data. We knew the broad literature, the table structures and the earlier results. The plan checksums detect edits but do not certify when the analyses occurred. We have no external preregistration, sealed outcomes or correction across the full research program.

## Evidence and reproducibility

Only aggregate tables are read. The four downloaded files stay outside the archive. No access to biobank participants is needed.

* [Lee et al.](https://doi.org/10.1158/1055-9965.EPI-24-1168), Tables 1 and 3. Korean genetic associations are pooled as in the prior analysis, including its documented malformed bound.
* [Codd et al.](https://doi.org/10.1038/s41588-021-00944-6), Tables 11 and 12. We use the log hazard ratio per SD of usual leukocyte telomere length, corrected for regression dilution. Baseline cases were excluded. Subsequent records can include secondary diagnoses. They do not give exact onset dates. The MR column uses combined cases and log odds ratios. The UK genetic and observational columns share participants.
* [Nakao et al.](https://doi.org/10.1038/s41588-026-02567-1), Table 4, 203,274 participants in the pooled analysis. We use published logistic coefficients for telomere length estimated from blood sequencing. The polygenic score and residual associations come from a European ancestry subset. The genetic score uses UK-derived information. The authors already document differences for proliferative conditions.
* [Allaire et al.](https://doi.org/10.1016/j.xhgg.2023.100201), Table S7. Use each biobank's separate qPCR-based logistic estimate. Table S7.1 already compared findings with Codd. The new question here concerns incremental prediction with refitting, across diagnosis categories. Participant overlap between US studies cannot be excluded from summaries.

### How the scores work

Use unweighted ridge on training diagnoses with an unpenalized intercept, training standard deviations and a penalty of 0.1 times training size. A model never sees a held-out target coefficient in fitting, scaling or selecting the penalty. Some controls do use published counts and standard errors in the target. These are retrospective diagnostics and would not all be available prospectively. The UK source-only and metadata-free checks show what survives without them.

The UK endpoints were matched manually across ICD definitions and phecodes. See [the map](ORGANS.md) for approximations. The two hospital comparisons use exact numeric codes, labels and category text ignoring case. Of 1,227 matches, 1,224 had unsuppressed data and 1,006 had at least 100 cases in each study. US controls use both published proliferation indicators, log cases and log standard errors in each of the three populations and the opposite hospital's estimate. Related codes and several diagnoses from one participant can be correlated.

First average squared errors within each category, then average across categories. Report 100 × (1 − model error / comparison error). Equal-sized categories for scoring do not imply equal sizes in fitting. The fixed-prediction 10,000 category resamples in the main files give narrower ranges in some comparisons. The [post-scoring analysis](stress.py) rebuilds ridge from group second moments, draws 5,000 category resamples, and excludes every copy of each test group during fitting. It separately chooses penalties from 0.001 through 10 in powers of ten by inner category exclusions. Its two-category omissions remove fixed errors only. The 10,000 SE perturbations in the UK test assume independent Gaussian noise and cannot reconstruct participant covariance. None of the resamples addresses the full uncertainty of selecting diagnoses, studies or methods.

### Replay

From the extracted research archive with Python 3.11 or later, NumPy and openpyxl, run the following commands. The first needs access to the public PMC storage service. The second uses the same cached files offline. The explorer opens locally without a server or JavaScript.

```sh
python replay.py --incidence-only --download
python replay.py --incidence-only
python -m unittest tests.test_telo_incidence
```

From the repository root use the individual modules. Outputs are compared with the saved files, including comparison failures.

```sh
for check in evaluate extension organs hospitals stress
do
    python -m studies.telomere.incidence."$check" ~/.cache/telo-associations --download --check || exit 1
done
python -m studies.telomere.incidence.demo --check
```

Next test the same rule on a separate cohort with baseline measurements, dated follow-up and sufficiently many independent endpoints. Lock participant exclusions, endpoint definitions, comparators and analysis before outcomes are available. A study with longitudinal telomere measurements, independent measures of replication errors and follow-up in the same people would be needed to test the proposed biological connection directly.
