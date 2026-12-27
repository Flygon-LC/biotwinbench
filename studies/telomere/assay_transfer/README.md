# One signal, two childhood cancers

[Open the offline experiment](demo.html) · [First plan](PLAN.md) · [Follow-up plan](SPECIFICITY.md)

**A telomere measurement helped predict a separate laboratory result across two cancer types.** The simpler model using just that measurement was hard to beat. This is a reproducible example of transfer between studies, with a substantial negative result for the extra complexity.

C-circles are rings of telomeric DNA associated with alternative lengthening of telomeres. We asked how well the amount of telomere DNA in a tumor relative to its matched control predicts the result of a C-circle assay. The source papers had already reported associations. Our analysis tests prediction across diseases. Both measurements come from the same tumor. Nothing here predicts cancer onset, identifies a safe intervention, proves an aging mechanism or measures polymerase error rates.

## Train in one cancer, test in the other

| Held-out study | C-circle positives | ATRX alone | Ratio alone | Both | Gain from adding ratio to ATRX, 95% range |
|---|---:|---:|---:|---:|---:|
| Pediatric high-grade glioma | 24 / 63 | 0.2140 | 0.1215 | 0.1348 | 37.0% [21.8, 54.0] |
| Neuroblastoma | 43 / 117 | 0.1631 | 0.0796 | 0.0659 | 59.6% [43.0, 73.7] |

Scores are Brier errors, the mean squared difference between predicted probability and a zero or one lab result. Smaller is better. The gain is 100 × (1 − combined error / comparison error). We used a logistic model with a fixed ridge penalty of 0.05 on training-standardized inputs. No test labels or distribution statistics enter the fit. Ranges use 2,000 paired bootstrap samples of the two studies with refits, including the comparator. Both directions reuse the same data, so they are not independent replications.

* **What held up.** Both improvements over ATRX survived removing unclear ATRX records and changing the penalty tenfold either way. AUC rose from 0.665 to 0.894 in glioma and from 0.779 to 0.973 in neuroblastoma. None of 9,999 reassignments of the ratio within ATRX groups matched the actual error in either direction.
* **What did not.** Adding ATRX to the ratio increased error by 11.0% in glioma (gain range −45.8% to +23.9%). It reduced error by 17.3% in neuroblastoma (−4.3% to +35.2%). Adding a product of the two features did not resolve this. ATRX definitions and the ratio distributions differ between studies.
* **Simplest competitor.** A cutoff minimizing error on the training study alone scored 0.1111 in glioma and 0.0769 in neuroblastoma. It beat the combined model in glioma. The differences in the combined model's favor were −0.0237 [−0.0694, +0.0980] and +0.0110 [−0.0251, +0.0750] Brier units. We also checked cutoffs at 1, 2 and 1.0679. The last two were informed by the source studies, so they have an information advantage when evaluated on their own data.

See [all two-way comparisons](results.json). The test for the ratio passed. The test requiring contributions from both features failed.

## A stronger control in glioma

After seeing the main result we specified a second comparison using the same 63 cases. For each of five held-out folds, we refitted a model using age, sex, anatomical region, molecular subtype, ATRX, mutation count, coding burden and annotations of mismatch repair alterations. We counted a listing as an annotation, including a self-report. These variables do not establish a defect in any specific person.

| Model evaluated on glioma | Brier error | AUC |
|---|---:|---:|
| Within-study clinical and genomic control | 0.2228 | 0.673 |
| Same control plus the telomere ratio | 0.1268 | 0.881 |
| Within-study ratio alone | 0.1210 | 0.917 |
| Ratio alone trained in neuroblastoma | 0.1215 | 0.925 |

Adding the ratio reduced error by **43.1% [20.2, 55.9]**. The gain was 43.6% with penalties chosen separately inside training folds. In 20 additional partitions it ranged from 30.7% to 46.9%. No reassignment within test fold and ATRX group out of 4,999 matched the actual error. The ratio-only model trained in neuroblastoma beat the within-study multivariable control by 45.5% [16.6, 69.4]. That control has many inputs and little training data. Its weaker performance gives no evidence of superiority over a well-fitted ratio model.

Ranges use 1,000 paired refits with resampling within fixed folds for glioma and within the training series for neuroblastoma. The intervals condition on these collections. Repeated splits are a sensitivity check on the same people. They do not increase sample size.

## A second readout

On 27 of these gliomas, a separate microscopy assessment recorded ultrabright telomeric foci. We applied the same two-input neuroblastoma model without changing its fit or using microscopy labels. Its predictions disagreed with microscopy once at a 0.5 threshold. The C-circle assay disagreed twice. The combined forecast reduced Brier error by 0.0253 compared with using the C-circle call as a hard prediction, with a range of −0.0748 to +0.1365 over 2,000 paired refits. This small, selected subset cannot resolve which method is better. The assays measure related but distinct properties. [Follow-up results](specificity.json).

## Data and limitations

* [Hartlieb et al., Supplementary Data 3](https://www.nature.com/articles/s41467-021-21247-8). We reused the previously analyzed diagnostic set with paired controls, C-circle results, clinical fields and follow-up. Selection included subtype enrichment. The source reports a log2 tumor/control ratio. The ATRX indicator uses reported structural changes and non-intronic sequence changes. Missing sequence status without documented alteration counts as negative, with a separate exclusion check.
* [Stundon et al., Supplementary Table S2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10326481/). Of 85 pediatric high-grade gliomas, we kept only the 63 with a recorded C-circle test. We excluded the 22 without it. The composite ALT designation uses telomere information and would risk circular evaluation. We used the recorded C-circle field and took log2 of the supplied tumor/normal ratio. ATRX uses the study's somatic classification.
* Both are retrospective, selected tumor series. The clinical setting, control tissue, ascertainment, sequencing, assay thresholds and genotype annotations can shift between studies. The studies cover different diseases. Participant independence across publications was not verified by record linkage. Ratios quantify relative DNA abundance and can reflect the same material the assay detects. This may account for part of the transfer. These are not tests of physiological feedback. Additional targets and datasets explored elsewhere in TeloBench increase the possibility of selective findings.
* The main and follow-up plans were recorded locally before their respective calculations, without external timestamps. No benchmark points have changed. In a separate TeloBench analysis of timed clinical outcomes the added link to genomic damage failed the planned checks.

## Replay

In a clean Python 3.14 environment install numpy==2.5.4, scipy==1.18.1 and openpyxl==3.1.5. Run these commands from the repository root. In the standalone archive use the top-level replay.py instead.

```sh
python -m unittest tests.test_telo_assay_transfer
python studies/telomere/assay_transfer/replay.py ~/.cache/telobench-cross-cancer --download
```

The first run fetches just two public spreadsheets. Omit --download to replay offline. Keep the cache private outside the code folder. No individual records or identifiers are bundled. The study terms apply separately. Inputs and analysis plans have pinned SHA-256 checks. [Audit](audit.py) shares the loaders and folds but uses a separate optimizer and rank statistic for the main point estimates. Full replay recomputes the resampling results and verifies the demo. Numerical replay uses the stated library versions.
