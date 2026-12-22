# Testing tissue-specific RNA readouts against human measurements

**Tissue identity helps predict bulk RNA changes. We could not show that the simulated cell dynamics add accuracy beyond a tissue-specific age trend.** We therefore added an optional readout to the whole-body simulator and left the rates that move sites between cellular states unchanged.

Run from an installed checkout. The first command creates a self-contained interactive report and prints the [scores and curves](../evals/aging_rna.json). The second adds the calibrated band estimates to the standard baseline under `rna.predicted_changes`.

```sh
biotwinbench aging-rna --html exports/aging_rna.html > tissue_report.json
biotwinbench aging --rna --end-age 69 > body_with_rna.json
```

For Python, call `aging_rna.project(aging.simulate())` using the two modules in `biotwinbench.simulators`. Use uninjured baselines covering ages 20–69. Later ages do not contribute. Changing the developmental seed or arm changes the simulated input while keeping the calibration fixed. These alternative runs are sensitivity experiments. There are no corresponding donor interventions to support projections after synthetic injuries or rate changes.

## What changed

The [earlier comparison](aging_markers.md) used age bands that varied by organ. A straight line in age matched the apparent ordering. The [new analysis plan](aging_rna_plan.md) fixes the same four age bands for every tissue, tests donors excluded from fitting and includes both a chronological age control and an independent staining comparison. We recorded the plan after seeing age and tissue counts and before extracting the gene measurements. This was an internal plan. The staining data were already visible.

We processed 3,363 donor–tissue observations from 889 adult donors in [GTEx v8](https://gtexportal.org/home/datasets/). One donor can contribute to multiple tissues. Splitting by the final bit of SHA-256 of the public donor ID keeps every donation from one person on the same side. Even parity gives 451 fitting donors. Odd parity gives 438 test donors. We use open-access summary expression and annotations. The repository [fixture](../biotwinbench/simulators/aging_gtex_v8.json) contains counts, means and sample standard deviations without donor identifiers.

| Sample used for each system | Fit | Test | Test donors by band in ascending age order |
|---|---:|---:|---|
| Aorta | 226 | 197 | 34, 35, 69, 59 |
| Spleen | 116 | 121 | 21, 26, 50, 24 |
| Liver | 124 | 97 | 8, 13, 39, 37 |
| Lung | 287 | 269 | 28, 45, 96, 100 |
| Skeletal muscle | 400 | 375 | 59, 62, 124, 130 |
| Transverse colon | 214 | 181 | 44, 35, 59, 43 |
| Suprapubic skin | 290 | 290 | 48, 45, 95, 102 |
| Ovary | 97 | 79 | 18, 22, 22, 17 |

The bands are 20–39, 40–49, 50–59 and 60–69. We exclude the seventies because of sparse coverage. Brain and kidney cortex have fewer than five donors in at least one split and age band. Each tissue samples only part of its simulated organ system. Ovary represents a single sex. We do not adjust for sex, cause of death, ischemic time, sampling site, batch or cell mixture. The first band pools donors from two decades. The proportions within bands can differ by tissue and split. This is a cross-sectional comparison within one study. It cannot measure aging within an individual.

### What is measured

The [GTEx data](https://www.gtexportal.org/home/faq) give gene-level transcripts per million (TPM) and decade age bands. We use CDKN2A (ENSG00000147889.17) and CDKN1A (ENSG00000124762.13). We take log₂(1 + TPM) per sample, average within donor and tissue, then average donors within a band. We subtract each tissue's 20–39 mean separately within each donor split. The unit of error is an absolute difference in these log contrasts.

The simulator uses seed 42, original arm and 12 steps per year. At each age the predictor is the logarithm base two of the arrested fraction among occupied tissue sites, `(transient + persistent) / (1 − vacant)` inside the logarithm. We average log values equally over integer ages within each band and subtract the 20–39 mean. This differs from the earlier site-based staining check. The denominator excludes vacancies because they contribute no RNA. The correspondence between an occupied model site and an RNA-producing cell is an assumption.

For each gene and a predictor x, estimate a nonnegative slope through zero as `max(0, sum(x × y) / sum(x²))`, where y is the fitting group's RNA contrast. Fit one shared slope over all tissues and one local slope per tissue. The new readout uses their 50/50 average. This reduces the influence of small fitting groups. It also limits the model's ability to represent decreases. For liver CDKN2A, the negative local estimate becomes zero and the shared term still predicts an increase. The code fits no values from the held-out group. Test group means enter scoring only, including the test reference mean.

### How the alternatives performed

Mean absolute error omits the forced zero at the reference age. Each of eight tissues and three later bands counts equally. Smaller is better. The reverse check swaps donors between fitting and testing and refits all slopes. It reuses the same sample.

| Method | CDKN2A | Reversed | CDKN1A | Reversed |
|---|---:|---:|---:|---:|
| Tissue-calibrated simulation | 0.09396 | 0.09640 | 0.26557 | 0.18455 |
| Shared simulation slope | 0.16375 | 0.16692 | 0.29106 | 0.21276 |
| Tissue-calibrated linear age | 0.09155 | 0.09484 | 0.26645 | 0.18382 |
| No change | 0.22329 | 0.24798 | 0.32552 | 0.30367 |
| Fitting mean across tissues at each age | 0.16031 | 0.15783 | 0.29036 | 0.20654 |
| Repeat each tissue's fitting contrasts | 0.05810 | 0.05810 | 0.29284 | 0.29284 |

The linear control uses the same nonnegative 50/50 calibration with band-mean age differences of 15, 25 and 35 years in place of simulated states. Its errors are nearly identical. Repeating the measured fitting contrasts performs best for CDKN2A. The tissue calibration cuts error against a shared simulation slope by 42.6% for CDKN2A and 8.8% for CDKN1A on the primary split. CDKN1A is particularly sensitive to the eight donors in the liver reference group. Excluding liver from scoring lowers its calibrated error from 0.266 to 0.176.

We compare every pair of tissues within each nonreference age band. The calibrated readout gets 72/84 CDKN2A orderings and 48/84 CDKN1A orderings right. The shared slope gets 37/84 and 36/84. Linear age with tissue calibration gets 73/84 and 47/84. These comparisons reuse donors, tissues and reference means. Predicted ties receive half credit and observed ties are skipped.

### Additional sensitivity checks

After examining the results we omitted each tissue in turn from the error average without refitting. All eight omissions preserved the improvement over the shared slope for both genes. Removing spleen reverses the small CDKN1A advantage over linear age.

In a second exploratory check we resampled the 438 held-out donors 2,000 times with replacement within their age bands, keeping each person's tissues and both genes together. We recomputed the reference means in each draw and held training and predictions fixed. All draws retained all tissue groups. The [central 95% of resampled error differences](../evals/aging_rna_sampling.json) for calibrated minus shared was −0.07595 to −0.04504 for CDKN2A and −0.03903 to +0.01141 for CDKN1A. The CDKN1A range crosses zero, so a change of test donors can erase or reverse that gain. Against linear age both ranges include zero. These descriptive ranges omit uncertainty in the fitted slopes, tissue selection and systematic study differences.

## Does the RNA ordering transfer to protein staining?

It failed this check. For the three overlapping systems the oldest versus youngest GTEx CDKN2A estimate ranks lung above colon above liver. The independent [Park et al. study](https://doi.org/10.1038/s12276-024-01354-4) has the opposite order for old-to-young ratios of p16-positive cells. The calibrated readout matches 0/3 pairs, the shared readout 3/3. The linear and repeated-training controls also match 0/3. None of these individual staining comparisons was significant. Three pairs from three organs cannot establish that the shared model is superior.

Approximate percentages below were digitized from [Supplementary Figure 1a](https://static-content.springer.com/esm/art%3A10.1038%2Fs12276-024-01354-4/MediaObjects/12276_2024_1354_MOESM1_ESM.pdf), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We linearly mapped the vector bar tops between the zero and upper y-axis ticks and checked the means against the plotted points. The panel maxima were 1%, 2%, 1.5%, 1.5% and 0.2% respectively. The [calculation](../biotwinbench/simulators/aging_rna.py) retains extra digits for ratios without implying that level of experimental precision.

| Compartment | Younger % | Older % | Younger / older n |
|---|---:|---:|---:|
| Colon epithelium | 0.1191 | 0.1649 | 12 / 12 |
| Colon stroma | 0.4024 | 0.5915 | 12 / 12 |
| Lung alveola | 0.1428 | 0.1813 | 20 / 34 |
| Lung stroma | 0.2239 | 0.2403 | 20 / 34 |
| Liver parenchyma | 0.00806 | 0.01343 | 19 / 30 |

We use the geometric mean of compartment ratios within an organ. Liver has the smallest denominator, so rounding to two decimal places would erase its contrast. The surgical groups are older at the upper end than the GTEx panel, with different diagnoses and sampling. This compares order only, with no conversion between RNA concentration and staining. Gene-level CDKN2A includes transcripts other than p16. Neither gene identifies a senescent cell on its own. See the [in vivo measurement guidelines](https://pmc.ncbi.nlm.nih.gov/articles/PMC11790242/).

## Rebuild from source

The fixture and report are usable offline. For an independent rebuild download these three open-access files from the [GTEx Portal](https://gtexportal.org/home/datasets/) into a directory outside the repository. The compressed matrix is about 1.63 GB.

- [Gene TPM matrix](https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz)
- [Sample attributes](https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt)
- [Donor age bands](https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt)

Set `GTEX_DIR` to that directory. The [importer](../scripts/build_aging_rna.py) checks file digests and reads the needed gene rows. The [sampling check](../scripts/check_aging_rna_sampling.py) verifies both sets of held-out contrasts before resampling.

```sh
python scripts/build_aging_rna.py "$GTEX_DIR" > rebuilt.json
cmp rebuilt.json biotwinbench/simulators/aging_gtex_v8.json
python -m scripts.check_aging_rna_sampling "$GTEX_DIR" > resampled.json
cmp resampled.json evals/aging_rna_sampling.json
```

We obtained the open-access data from the GTEx Portal on December 22, 2026. We thank the donors and their families. GTEx received support from the NIH Office of the Director Common Fund and NCI, NHGRI, NHLBI, NIDA, NIMH and NINDS. The selection, transformations, comparisons and interpretation are ours.
