# Testing estimated telomerase activity against later progression

[Explore the results offline](demo.html) · [Study plan](PLAN.md) · [Time-to-event plan](FOLLOWUP.md)

**The proposed link did not improve predictions reliably.** Combining an RNA estimate of telomerase activity with genomic damage looked promising in two small tests. Clinical information alone beat both forecasts. In a larger analysis that kept shorter follow-up, the link lost to a model that already knew about cell division, tumor purity and genomic damage. None of the four planned tests passed its full criteria.

These are retrospective research checks. They carry no leaderboard points. The three analyses in people overlap. Their samples must never be added together or called three independent replications.

## The most informative failure

Among 1,129 people from eight cancer groups with 161 distinct tissue source codes, there were 180 recorded progression-free interval events within three years. One had no comparison in the held-out fold. We compared 179 events to people still at risk and observed at the time. A model gets a better log score when it assigns more probability to the person who actually experiences the event. Subtracting the log of the size of each risk set gives equal odds a loss of zero.

| Inputs | Centered log loss ↓ | Correct ordering of 3,533 pairs ↑ |
|---|---:|---:|
| Clinical | −0.0529 | 62.3% |
| Clinical and estimated activity | −0.0699 | 61.8% |
| Clinical and genomic control | −0.0756 | 61.3% |
| Control and estimated activity | −0.0746 | 60.7% |
| Also include activity × damage | −0.0647 | 60.5% |
| Control and five additional cell division genes | −0.1116 | 60.9% |
| Also include estimated activity and its product with damage | −0.0970 | 59.9% |

* Against clinical information alone, the full link gained 0.0118 natural log units per event (95% site refit range −0.1316 to +0.0603). Pair ordering deteriorated.
* Against the clinical and genomic control, the gain was **−0.0109** (−0.0589 to +0.0165). It stayed negative at both other penalties and after omitting each cancer type from scoring. The training fits still included those cancer types.
* Against the same model without the product, the gain was −0.0099 (−0.0531 to +0.0113). Shuffling estimated activity within held-out fold, stage and cancer type gave a loss as low or lower in roughly a third of comparisons. The corrected tail fraction was 0.34.
* The clinical plus activity row was specified in the plan and added during the audit when its absence was noticed. No earlier number or criterion changed. [All results and sensitivities](followup.json).

Entry starts on the later of diagnosis and the recorded RNA sampling date. Eligible samples were collected from day −30 through day 365. At each event we compare people with the same cancer type in the same held-out fold who entered strictly earlier and whose follow-up has not yet ended. We fit a penalized Cox model with shared coefficients, disease-specific risk sets and Breslow ties. Pair ordering counts strictly later observed times and gives half credit for tied predictions. Refit ranges use 500 valid whole-site draws out of 501, fixing folds and external enzyme calibration. Selection, informative loss to follow-up, earlier treatment and the proportional hazards assumption can still matter. This estimates relative risk within the observed sets. It cannot forecast an individual's absolute risk.

## How the model was built

1. **Check a measurement.** From [Noureen et al.](https://www.nature.com/articles/s41467-020-20474-9) we used 28 glioma cultures, 11 bladder lines and 15 lung lines with enzyme measurements. Fit a nonnegative ridge prediction of relative activity from relative TERT RNA and EXTEND. Center midranks within panel. Train on two panels and evaluate on the third, giving panels equal weight. This assumes a batch of readings for ranking. EXTEND already includes TERT and POLE2. These inputs overlap.
2. **Transfer the measurement.** The fit using all three panels assigns weights 0.1534 and 0.4480 to TERT and EXTEND. These weights are fixed before the patient analyses that use the estimate. Relative RNA measurements in people use the training distribution for their cancer type. No human follow-up is used in calibrating the enzyme estimate.
3. **Ask if the extra information matters.** The clinical controls include stage, age, squared age, sex and collection time. Fixed-date models include cancer type and its interaction with stage. The genomic control adds MKI67, stemness, purity, nonsilent mutation load, fraction of genome altered, homologous recombination deficiency and products of the last three with MKI67. The damage score averages their three centered ranks. We add estimated activity and its product with damage, then compare against fits that exclude either or both terms.
4. **Keep sites apart.** Assign whole tissue source codes to five folds by descending size. These codes may represent more than a single hospital. Train every clinical comparison again on the other folds, including all scaling and molecular rank transformations. This tests site transfer within one public atlas. The source work already studied these tumors. No claim of new data, blinded external validation or prospective registration is warranted.

## Why a small positive number can mislead

**Assay.** Combining the two readings reduced mean squared rank error 36.4% compared with a constant prediction. Against EXTEND alone it increased error 0.23% (95% gain range −14.20% to +14.13%, 2,000 within-panel bootstrap refits). The workbook and the [authors’ Figure 1 tables](https://github.com/NNoureen/EXTEND_datacodes/tree/03d15d887077d34cb04e13f476976a44edda3557/Fig1) agree on activity and EXTEND. TERT values differ on all 11 bladder lines. With the alternate values the gain was +0.64% (−16.58% to +25.21%). Neither passed. [Plan](BRIDGE.md) · [Discrepancy handling](ASSAYS.md) · [Scores](assay.json)

**Year one to year three.** The first analysis used three separate RNA markers (EXTEND, TERT, POT1) and their products with damage. It preceded enzyme calibration. Among 106 people with 17 events and 17 source codes, Brier error fell from 0.15861 to 0.15061 against the genomic control. The gain of 5.04% had a refit range of −31.08% to +22.84% (498 valid draws of 500). The gain was +11.99% for breast cancer and −1.93% for thyroid cancer. Shuffling the block gave a tail fraction of 0.004, yet clinical information alone scored 0.14983 and the interaction contributed just 0.47% over adding the markers alone. [Results](results.json)

**Day 180 to year two.** After seeing the earlier result and its small event count, we added an earlier landmark and used the calibrated estimate. Among 172 people with 42 events and 33 source codes, the 2.06% reduction in Brier error against the genomic control had a refit range of −11.05% to +6.31% (500 valid refits). Five of 250 expression-matched comparison pairs did at least as well. This check does not account for all the questions explored. The model lost 5.49% against clinical inputs alone and 0.23% against its own additive fit. [Expression rules](MATRIX.md) · [Results](bridge.json)

Both fixed-date analyses include only people who were event-free and observed beyond the landmark, with known event status at the horizon and at least 30 such records per cancer type. Errors are mean squared differences between clipped predictions and binary outcomes. Gain is 100 × (1 − linked error / reference error). The first analysis required gains under each disease omission and neither analysis passed its uncertainty requirements. These percentages cannot be compared directly with the time-to-event log scores. Plans were hashed locally before each analysis. Each follow-up plan was informed by previous results.

## Sources and exclusions

We joined the [NCI clinical resource](https://gdc.cancer.gov/about-data/publications/PanCan-Clinical-2018), [DNA damage study](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018), [PanCancer expression matrix](https://gdc.cancer.gov/about-data/publications/pancanatlas), RNA supplements and [GDC case metadata](https://gdc.cancer.gov/documentation/selecting-common-cross-study-clinical-data-elements). The progression-free interval is a composite endpoint, including more than tumor progression alone. See the clinical resource for definitions and cancer-specific caveats.

Of 11,160 clinical records, 8,358 unique primary RNA scores were available. There were 7,529 matched, 5,407 clinically eligible and 5,231 complete measurements. We excluded LGG, used to develop EXTEND, and SKCM, where many samples were collected later. Only 3,300 had a collection date on the RNA vial, 1,573 were within the one-year window and 1,324 still had follow-up at entry. Requiring 50 eligible people per cancer group left 1,129 for the time-to-event test.

RNA matching uses the full aliquot identifier and the collection date of that vial. Each included case uses diagnosis as time origin. DNA matches the primary sample code through character 15. We do not have separate dates for every DNA vial. Restricting to complete dated records can change the case mix substantially. The score cannot establish a causal role for telomerase, direct polymerase error rates, safe telomere extension or effects on aging. A decisive replication would need a separate cohort with timed direct enzyme and fidelity measurements and later outcomes, with the models frozen before any outcomes are inspected.

## Reproduce

Use Python 3.14, NumPy 2.5.4, SciPy 1.18.1 and openpyxl 3.1.5. From the repository root run the following. In the standalone bundle use the top-level replay.py instead.

```sh
python -m unittest tests.test_telo_progression
python studies/telomere/progression/replay.py ~/.cache/telobench-timed --download --full --audit
```

Use a private cache outside the checkout. Public data are subject to their source terms. Never share the cache. Only source code, plans and aggregate results are included. The full comparison needs the 1.88 GB expression matrix. Omit --full for the first landmark and the assay checks. After downloading, omit --download for offline verification. The source checker rejects changed files or date inventories. Run on the stated environment for exact numerical comparisons.

The optional [second implementation](audit.py) uses the same source parsing, eligibility and fold assignment. It reconstructs ranks and features, solves augmented least squares, checks enzyme weights by nonnegative least squares, and separately forms risk sets and fits a dense Cox model using BFGS. It checks primary point estimates within 0.000001, including the larger analysis even without the expression matrix. It does not independently check raw data curation, bootstrap intervals or placebos.
