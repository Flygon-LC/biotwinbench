# Where do the repeats turn up?

[Interactive study](demo.html) · [RNA model](../../../biotwinbench/simulators/telomere_terra.py) · [Junction model](../../../biotwinbench/simulators/telomere_junctions.py)

**Bone and soft tissue account for most of an apparent gain.** Holding out related tumor projects together gave an average 5.12% reduction in squared probability error for the presence of telomeric insertions. After removing both of the most favorable families from training and testing, refitting left 0.08%. This is an exploratory sensitivity check after two inconclusive junction tests and a failed RNA transfer. The 17-family median was 1.14%.

A separate test on 284 cancer cell lines found a small ranking gain for new chromosome ends. The planned replication criterion was missed. In a separate test on 80 lung tumors, adding paired telomere measurements slightly worsened the ranking. [External test](#7-transfer-to-lung-tumors-outside-icgc). [Jump to the cell-line check](#6-a-different-measurement-in-cell-lines).

These are measurements of existing tumors and cancer cell lines. No experiment measures an individual's future cancer risk, DNA polymerase accuracy, telomerase activity or response to treatment. The models do not simulate an intervention or establish a safe way to extend telomeres. Official rankings are unchanged.

## What was measured?

[Sieverling et al.](https://doi.org/10.1038/s41467-019-13824-9) published tumor and comparison sample telomeric DNA content, repeat patterns, RNA measurements and annotated insertions within [PCAWG](https://doi.org/10.1038/s41586-020-1969-6). We matched the public summary table to [UCSC Xena](https://pcawg.xenahubs.net/) project and participant metadata, tumor purity, ploidy and substitution signatures. All 2,519 specimens mapped to distinct donors. The local plans were written in sequence, with earlier results and published associations known. Other BioTwinBench studies use overlapping samples. There is no independent registration or replication cohort.

* TERRA is a telomeric repeat-containing RNA signal. We predict normalized repeat reads using measurements from DNA sequencing. TERRA read counts may reflect library and mapping differences. Only eight of 825 primary tumors with paired RNA showed nonzero signature 10a or 10b. This study cannot support a polymerase-specific estimate.
* A junction call here means the original study found evidence for a somatic insertion of telomeric DNA at an unexpected location. This outcome and the input measurements can share sequencing artifacts. Nine repeat-pattern distances in the published data use a reference trend fitted across TERT-altered samples, including possible held-out samples. These are precomputed features. We keep the separate DNA-only comparison and exclude the paper's ALT probability, which uses junction calls.
* The simpler background includes log breakpoint burden and its square, age and missingness, sex, estimated tumor purity and ploidy, genome doubling, substitution burden, TERT alterations and truncating ATRX/DAXX changes. The broad background adds 39 substitution signatures. The telomere panel adds log tumor and matched control DNA content and nine repeat-pattern distances. No insertion or RNA outcome is passed as a junction predictor.

## 1. The RNA relationship changed sign

[Plan](PLAN.md) · [Results](results.json) · [After scoring](robust.json)

Train a regression on 343 primary tumors in one US project set and estimate differences in log-transformed TERRA within each held-out project and histology. Reverse direction for 341 other tumors. Equal group weights. Compared with refitting the same context model without the two DNA measurements, the gain in squared error was **−8.78%** [−18.22, −0.24] and **−2.21%** [−6.94, +0.48]. Both tree comparisons were negative too. The simpler regression on the tumor/control log ratio learned slopes of −0.18 and +0.28. Removing any one US project before training did not reverse either failure. An exploratory rotation keeping related projects together also lost to predicting no differences.

Using all 684 US samples to predict 124 European blood tumors yielded +0.58% [−7.21, +5.01]. One project lost and one gained. Neither the primary test nor the intended evidence of TERRA specificity emerged. These intervals resample participants within fixed groups, including training refits for regression. The RNA score forgives group mean shifts. See the first plan for the TERT RNA comparison, ranking, detection and purity sensitivities.

## 2. The geographic test missed the planned rule

[Plan](INSERTIONS.md) · [Results](insertions.json)

After the RNA failure we switched to a different outcome. Train on 646 US primary tumors. Hold out 1,435 primary tumors without measured RNA in 17 non-US projects. Of these, 352 had at least one insertion. Predict presence using refitted logistic models, with equal project weight. Percentages below are relative reductions in mean squared probability error (Brier error). Positive numbers mean less error. They are not percentage points of cancer risk or classification accuracy.

| Added measurement or model | Gain | Paired 95% interval |
|---|---:|---:|
| DNA over broad background | +1.59% | −4.29 to +5.10 |
| Repeat patterns after DNA | +0.71% | −5.58 to +4.53 |
| Both over broad background | +2.29% | −6.80 to +6.83 |
| Both in boosted trees | +7.04% | +2.73 to +11.12 |
| Fixed break opportunity offset vs full logistic | −7.67% | −12.18 to −2.05 |

The logistic panel won in only 7 of 17 projects. It beat 999 within-project breakpoint-matched reassignments, but lost 7.96% across Japanese and Chinese projects and 4.60% in the higher-purity subset. The boosted model lost 10.26% in the same geographic subset. Tree intervals hold fits fixed. These project labels describe study sites, not ancestry. A proportional opportunity assumption did worse than learning the relationship to break count.

## 3. Smaller projects and nonprimary samples

[Plan](RESERVE.md) · [Results](reserve.json)

We saw that removing signature counts helped, then used the simpler background for this follow-up. Refit on all 2,081 primary samples. Test on **289 other people**, weighting two groups equally. The 164 primary samples in smaller project sets gained 2.42%. The 125 recurrent or metastatic samples gained 4.97%. Together the gain was **3.99% [−3.32, +9.49]** versus the simpler background and +14.36% [+5.19, +20.38] versus breakpoints alone. An alternate project bootstrap gave −1.59 to +9.51% versus the simpler model. The two largest nonprimary projects disagreed (+7.70% MELA-AU and −3.46% SKCM-US). The stronger control prevented a positive conclusion. Some small primary samples appeared earlier in the RNA task.

## 4. How much does the split matter?

[Rotation](ROTATION.md) · [Results by project](rotation.json) · [Family analysis](FAMILIES.md) · [Omission results](families.json)

Both checks reuse the 2,081 samples after model comparisons. The model averages probability predictions from a logistic regression and shallow boosted trees. Both learners are refitted with and without the extra fields. Each project takes a turn as the only held-out project. The 32-project average Brier error fell from 0.16324 to 0.15608, a **4.38%** improvement. Eighteen projects gained. Giving all participants equal weight yielded 3.16%. Reassigning the measurements 999 times among people in the same project and predicted background risk quartile always produced worse average errors. This breaks other covariate relationships too.

* Project resampling with fits fixed gave +0.25 to +9.23%. The DNA and repeat-pattern increments each had intervals spanning zero. A five-fold project bootstrap with logistic refits yielded +2.57% [−3.71, +8.79].
* With a whole tissue family held out, the mean across 17 families was +5.12% with a delete-one-family jackknife interval of −5.20 to +15.44%. No single family omission erased the gain. Removing the two most favorable families together reduced it to +0.08%. This last comparison deliberately selects extremes. It is a stress test, not an unbiased estimate.
* A direct follow-up would require independent sarcoma projects with insertion calls and a repeat reference built without test samples. The current data cannot separate shared measurement effects from telomere biology.

Intervals are descriptive. Initial and reserve logistic intervals use 1,000 paired participant resamples within fixed projects with refitting. The limitations include exploratory model choice, many comparisons, large project differences and a shared processing pipeline. The original studies and negative findings should accompany any claim.

## 5. A second team's calls on the same tumors

[Plan](SECOND_CALL.md) · [Results](second.json) · [Tan et al., 2024](https://doi.org/10.1016/j.xgen.2024.100588)

The two teams' public tables match on all 2,519 specimens. Apply the original family forecasts without fitting or calibrating to Tan's labels. In the 2,081 primary tumors, the two labels for any somatic event agreed 90.6% of the time. Tan's counts include 421 positive samples, 258 with neotelomeres (new chromosome ends) and 271 with arm fusions. The categories can overlap. Both teams analyzed short reads for these tumors, so the comparison tests agreement across methods on the same material.

* With all 17 families, the telomere panel reduced Brier error by **6.25% [2.17, 11.34]**. Centering errors within projects left **6.01% [1.39, 11.69]**. The real panel beat 999 of 999 shuffles within project and baseline probability quartile.
* After dropping bone and soft tissue and refitting, the 1,987 remaining samples gave **1.13% [−0.81, 3.04]** and **1.03% [−1.52, 3.86]** after centering. The planned specificity check against germline calls was underpowered. Only one family qualified, below our minimum of five.
* Within each project we checked whether adding telomere measurements puts positive cases higher in the ranking. AUC differences are fractions. Each row uses projects with at least three positives and three negatives per relevant outcome.

| Change in AUC | All families | Excluding bone and soft tissue |
|---|---:|---:|
| Any somatic event | +0.027 [0.004, 0.050] | +0.003 [−0.018, 0.022] |
| Neotelomeres | +0.053 [0.026, 0.081] | +0.046 [0.017, 0.076] |
| Arm fusions | +0.033 [0.007, 0.059] | −0.001 [−0.030, 0.026] |
| Neotelomere gain minus fusion gain on common projects, exploratory | +0.033 [0.001, 0.063] | +0.043 [0.003, 0.085] |

**A narrower lead.** After seeing the subtype results we compared gains on the same projects (19 projects in 11 families, then 17 in nine). Adding only the two DNA content measurements to the background and refitting, omitting the repeat-pattern distances, gave paired differences of +0.041 [0.010, 0.073] and +0.039 [0.008, 0.071]. This suggests testing neotelomeres separately in an independent dataset. It does not identify a mechanism. All intervals here resample families 5,000 times with fitted predictions fixed, without adjustment for multiple comparisons. They omit training uncertainty and the choice of analysis after earlier results.

## 6. A different measurement in cell lines

[Plan](LINES.md) · [Results](lines.json) · [Post-score refits](line_audit.json)

We tested the narrower hypothesis on public cell-line summaries from [Hu et al.](https://doi.org/10.7554/eLife.66198) and [Tan et al.](https://doi.org/10.1016/j.xgen.2024.100588). Across the 326 lines on Tan's roster, 111 had at least one candidate site. One additional line with five sites was missing from the roster and excluded. We treat no recorded site as no call. The 284 lines with a separate exome estimate of telomere content span 22 tissue groups. Of these, 61 had a candidate new chromosome end and 58 had an arm fusion.

We refit on all other tissues each time, separately for each outcome. The background includes demographics, mutation rate, genetic flags, RNA levels and copy number. There is no equivalent breakpoint count or matched normal here. The new model adds a single telomere measurement. The primary estimate comes from GDSC exomes, with the study authors' batch correction across samples. That reduces the risk of shared sequencing noise with CCLE whole-genome calls. This tests transfer of a hypothesis to other material. The fitted predictor itself differs from the tumor model.

| Telomere measurement | Lines | Brier gain for new ends | AUC change for new ends | AUC change for fusions |
|---|---:|---:|---:|---:|
| GDSC exome | 284 | +2.28% [−1.17, +7.86] | +0.071 [0.021, 0.147] | +0.021 [−0.015, 0.054] |
| Exome excluding bone and soft tissue | 277 | +1.66% [−1.30, +6.37] | +0.051 [0.009, 0.111] | +0.012 [−0.016, 0.033] |
| CCLE genome on paired lines | 284 | +2.54% [−0.44, +7.46] | +0.063 [0.011, 0.135] | +0.052 [0.006, 0.106] |
| CCLE genome on all lines | 326 | +1.93% [−0.25, +5.33] | +0.036 [−0.010, 0.092] | +0.067 [0.026, 0.134] |

**The planned test fell short.** For new ends, Brier error fell from 0.17020 to 0.16632, improving in 14 of 22 tissues and beating 998 of 999 within-tissue shuffles. Weaker regularization gave +1.70% and boosted trees gave +3.88%. The primary error interval still spans zero. The shuffles ask if matching a measurement to the correct line matters within these tissues. They cannot tell us whether adding it will reliably help across different tissues.

The pooled AUC for new ends rose from 0.525 to 0.596, still weak in absolute terms. The improvement exceeded that for fusions by 0.0498 [0.0002, 0.1201]. Within the six tissues with sufficient positives and negatives for both outcomes the corresponding changes were +0.073 and +0.004. The contrast reversed on the full genome panel. Tissue effects, selection of paired lines, differences between assays, shared measurement artifacts and unmeasured genomic instability could all matter.

The table uses 5,000 paired tissue resamples with predictions fixed. As an exploratory sensitivity we removed each tissue in turn and reran every remaining fold. The Brier gains ranged from +1.04% to +8.07%. The approximate 95% jackknife interval was −10.60 to +15.16%. For the AUC difference between gains it was −0.067 to +0.166. Tissue sizes are very unequal. A separate Newton solver and direct pair counting reproduce the five primary effects within 0.000002 in the reported units, sharing extraction and scaling. Each five-element vector in the line results gives two relative Brier gains, two AUC changes and the first AUC change minus the second. New ends come first in each pair.

These are retrospective measurements in cancer cell lines. We have no direct test of normal human aging or future cancer in these samples.

## 7. Transfer to lung tumors outside ICGC

[Plan](LUNG.md) · [Results](lung.json) · [Tan table S17](https://doi.org/10.1016/j.xgen.2024.100588) · [Barthel supplementary table 1](https://www.ebi.ac.uk/biostudies/literature/studies/S-EPMC5571729) · [PanCanAtlas DNA damage response](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018)

**The cell-line lead failed this patient-sample test.** We fitted new models for the two chromosome-end events in 1,375 primary tumors from 16 non-US projects. Lung, bone and soft tissue were excluded. We evaluated on Tan's separate TCGA lung adenocarcinoma set outside ICGC. These are retrospective samples. We chose the question after seeing earlier results. The test uses neither the fitted cell-line model nor cell-line inputs.

Of 97 tumors, 96 had paired telomere estimates and 96 had the genomic background data. Different samples were missing, leaving 95 with both. The initial count of 81 exome pairs in the plan became 80 after joining the background table, before scoring. Fourteen of these had a candidate new chromosome end and 20 had a candidate arm fusion. A specimen barcode does not guarantee identical aliquots.

| Primary check on 80 exome pairs | Context | With telomere content | Change with refitted 95% interval |
|---|---:|---:|---:|
| New ends, Brier error | 0.14012 | 0.13986 | +0.19% reduction [−4.19, +4.10] |
| New ends, AUC | 0.663 | 0.645 | −0.018 [−0.124, +0.073] |
| Fusions, Brier error | 0.20560 | 0.20545 | +0.07% reduction [−2.58, +2.09] |
| Fusions, AUC | 0.535 | 0.542 | +0.007 [−0.060, +0.080] |

The difference between AUC gains was −0.025 [−0.154, +0.079]. Real measurements beat 519 of 999 matched reassignments for new ends. Using only the log tumor-to-normal ratio gave a +0.27% error reduction and a −0.013 AUC change. Using both measurements on all 95 tumors gave +0.39% and −0.004. The extra measurements did not reliably improve this forecast.

We resampled training projects and test cases 1,000 times, refitting each time. With predictions fixed, 5,000 test resamples gave −3.20% to +3.98% for the primary error gain. The test ranks continuous measurements within the unlabeled batch, so it needs a group of samples. These transforms stay fixed during resampling. Mutation and structural disruption inputs are imperfectly matched across sequencing platforms. The estimated associations could change with a larger sample, a better-matched assay or a different cancer type. The results file uses the five-element order from section 6.

## Replay

From a fresh Python 3.14 environment at the repository root run

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 scikit-learn==1.10.0
python -m unittest tests.test_telo_terra
python studies/telomere/terra/replay.py ~/.cache/telobench-terra --download
```

The replay verifies public input hashes, checks the aggregate results, re-solves 26 central losses with alternate solvers and checks the static demo. Omit the download flag for subsequent offline runs. The solver check shares the extracted arrays and does not independently verify raw assay calls or intervals. Keep study inputs in a private directory outside the checkout and follow their source terms. No participant-level inputs or fitted predictions are packaged.
