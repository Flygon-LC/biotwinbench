# Blood telomeres and lung fibrosis

[Interactive comparison](demo.html) · [Initial plan](PLAN.md) · [Cross-study plan](REPLICATION.md) · [New sites](HOLDOUT.md) · [Direction test](DIRECTION.md) · [Audit](AUDIT.md)

**The initial gain weakened on new variants.** For 126 genetic variants, adding an independent blood telomere association to a health-record estimate reduced prediction error by 42.7% in a clinically curated pulmonary fibrosis study. The reverse comparison was slightly worse with blood. With coefficients frozen and 119 new sites, the clinical gain fell to 11.7% with a range spanning zero. A simpler rule came close. Another 249 sites failed to confirm that blood alone could predict the direction better than the other lung study.

This is an unranked retrospective analysis in TeloBench. Each observation is a published genetic association in a group. A correct direction means predicting which allele is associated with higher odds of a recorded diagnosis. It says nothing about the percentage of people who will become ill.

## How the forecast works

We first measured how a genetic variant's association with shorter blood telomeres relates to its association with idiopathic pulmonary fibrosis (IPF). Each table provides a coefficient and a standard error. We predicted the lung coefficient at sites on one chromosome using a slope fitted to sites on the other chromosomes. A second model starts with the lung coefficient in another study. We compare its fitted predictions with those of a model that also includes blood. Both models can change how strongly they weight the other study. The simulator is a linear association model. Its inputs are estimates of inherited differences in blood measurements. It does not simulate an individual's telomere trajectories.

We divided each lung prediction error by its published standard error, squared it and averaged over the same sites for each comparison. Improvement is 100 times one minus the ratio of these means. A negative number means worse predictions. This metric gives precise estimates substantial influence. It measures prediction of noisy estimates. Brackets show 2.5th and 97.5th percentiles over 10,000 paired resamples of chromosomes, with predictions fixed. They describe sensitivity to the included genomic regions. They do not estimate uncertainty over people, laboratories or the choice among many analyses.

### 1. How much does an association in blood tell us?

The first panel contains 183 autosomal UK Biobank sites selected by a joint measure of two blood assays (PC1). We matched 134 to the clinical study. The remaining 49 comprised 33 non-SNP entries, six outside the frequency range and ten without an exact match. We used GRCh38 position and both alleles, checked frequency agreement and kept one marker per locus. [Details and results](susceptibility_results.json)

| Predicting the clinical lung estimate | Reduction in error |
|---|---:|
| Blood slope against zero association | 51.30% [27.77, 64.17] |
| Blood slope against using five established regions alone | 24.38% [−1.48, 45.19] |
| Adding blood to a refitted background model | 61.84% [37.94, 70.52] |
| Adding the signed blood coefficient after accounting for its magnitude and sign separately | 53.18% [16.65, 65.44] |

**The initial test failed one requirement.** The lower bound against using only the five regions near TERT, TERC, STN1, PARN and RTEL1 was negative. Removing those regions entirely and refitting left a 33.55% gain over predicting zero. Randomly flipping blood signs and refitting 4,999 times gave a one-sided value of 0.0002 for the full comparison to zero. We also repeated the comparisons using UK qPCR or US sequencing estimates on matched sites. These use the same lung outcomes.

The link was much weaker after diagnosis. Against predicting no association, the changes were −0.12% for [forced vital capacity change](fvc_results.json) across 124 variants, +2.48% for [gas transfer change](dlco_results.json) across 125 and −0.24% for [transplant-free survival](survival_results.json) across 126. All failed their criteria. The samples were smaller and selected on disease. These comparisons cannot rule out a relationship with progression.

### 2. What if we already have another lung study?

After the initial scores we used US blood estimates at 126 sites present in both lung studies. We had specified the health-record cohort as the new target. **That comparison failed.** The gain appeared in the reverse direction. The fitted slope for blood alone was 1.52 in the clinical data and 0.58 in the records. Applying the clinical slope directly to the records gave 47.94% more error than predicting zero.

| Change after adding US blood data | Clinical target | Record target |
|---|---:|---:|
| Other lung study as predictor | 42.73% [30.20, 51.26] | −1.31% [−4.02, 0.98] |
| Also fit the five known regions separately | 26.43% [9.92, 38.74] | −1.25% [−3.17, 0.39] |
| Ridge regression including variant features and blood sign | 46.53% [18.23, 60.15] | −1.26% [−4.50, 1.11] |

For the first row, leaving out all five regions before fitting gave +28.71% and −1.03%. Repeating on 60 sites selected in the US study gave +33.32% and −1.40%. These selections overlap. Neither comparison establishes an explanation for the difference between studies. [Cross-study estimates](replication.json) · [US selection](usa_results.json)

### 3. Does the advantage survive freezing the model?

We chose a clinical target after seeing the asymmetry. Starting with 714 rows of a separate published UK list, we excluded 356 ineligible, 182 too close to previous markers, 17 too close to stronger new candidates, and 40 with missing or ambiguous US matches. The 119 retained sites cover 22 chromosomes. All were more than 1 Mb from the earlier panels. A distance cutoff does not guarantee independence. These are new genomic locations in the same studies.

We kept all model parameters from the earlier 126 sites. For the clinical target, the combined forecast is 0.645 times the record estimate plus 1.139 times the US shortening estimate. The control is 1.214 times the record estimate. The clinical gain over this control was **11.70% [−5.05, 31.64]**. Randomizing the new blood signs gave a one-sided value of 0.0936. The gain over simply halving the record estimate was 0.60% [−16.58, 10.80]. Against zero the gain was 9.68% and fell to −1.57% after removing rs61638232. For the record target the combined model beat the lung-only fit by 4.36% but lost to zero by 1.19%. [Frozen comparison](holdout.json) · [Influence audit](audit.json)

An early local output reversed the clinical and record labels for this step. We corrected the direction before building the demo. A separate implementation reconstructs both forecasts using named source tables, checks the expected error against zero, and compares each site's contribution to the reduction in error.

### 4. A final check on direction

The blood sign alone matched 78 of 119 clinical directions, compared with 64 for health records alone. We therefore chose another panel using concordant associations in two blood studies. Of 250 selected sites, 249 matched both lung studies. The first result did not repeat.

| Correct signs, 249 sites | Clinical target | Record target |
|---|---:|---:|
| Blood | 131 | 138 |
| Other lung study | 136 | 136 |
| Combined | 142 | 143 |

The difference between blood and records for the clinical target was −2.01 percentage points [−11.42, 8.00]. The combined model predicted the clinical sign 57% of the time, but incurred greater squared error than predicting zero. Selection on blood association, shared cohorts and measurement error limit interpretation. [Direction results](direction.json)

## Sources and overlap

* [Burren et al., UK Biobank, ST5](https://doi.org/10.1038/s41588-024-01884-7) and [Nakao et al., UK and US blood summaries](https://doi.org/10.5281/zenodo.16689623) supply PC1 and assay coefficients. We reuse the [previous blood extraction](../genetics/summary.json), with selected rows and columns. [Nakao ST7](https://doi.org/10.1038/s41588-026-02567-1) identifies US sentinels. [Codd ST2](https://doi.org/10.1038/s41588-021-00944-6) supplies sites for the 119-variant test with coordinates converted using the [UCSC chain](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/). We transformed coordinates, selected single-base alleles and extracted effect estimates. The UK and US blood summaries and Codd supplement are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* The [clinical consortium](https://github.com/genomicsITER/PFgenetics) contributed the [seven-study discovery analysis](https://www.ebi.ac.uk/gwas/studies/GCST90984755) with 5,159 cases and 27,459 controls. [Zhou et al.](https://doi.org/10.1016/j.xgen.2022.100192) contributed the [record-based study](https://www.ebi.ac.uk/gwas/studies/GCST90399720) with 6,257 cases and 947,616 controls. We use each discovery set only. The [clinical paper](https://doi.org/10.1183/13993003.00506-2026) describes using independent record-based replication. UK Biobank contributes to the record analysis and UK marker selection. All of Us provides a separate exposure estimate. Genentech may overlap our [rare variant study](../carriers/README.md). We cannot audit participant overlap or resolve shared controls from summary statistics.
* Follow-up samples include [1,048 cases for lung capacity](https://www.ebi.ac.uk/gwas/studies/GCST90258669), [729 for gas transfer](https://www.ebi.ac.uk/gwas/studies/GCST90258670) and [1,481 for survival](https://www.ebi.ac.uk/gwas/studies/GCST90295971). Analyses use European ancestry summaries. The GWAS Catalog identifies the clinical discovery and two lung function files as [CC0](https://creativecommons.org/publicdomain/zero/1.0/) and lists [EMBL-EBI terms](https://www.ebi.ac.uk/about/terms-of-use/) for the other two. We distribute selected aggregate coefficients, aligned signs, standard errors, frequencies and derived results. The code license applies separately.

Multiple analyses and prior knowledge of telomere biology make this exploratory. A variant can affect both traits through different pathways. No result tests telomerase activation, DNA polymerase fidelity, cancer prevention, aging reversal or individual treatment response. The next decisive test would keep the clinical case definition, markers, signs and coefficients fixed and obtain another independently ascertained clinical cohort.

## Replay

Use Python 3.14 from the repository root or the extracted package. In a fresh environment run the following.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_fibrosis
python -m studies.telomere.fibrosis.replay
```

Open [demo.html](demo.html) locally. The default replay uses the included public summaries. To reconstruct them from original files and verify the indexed ranges, use a new cache outside the checkout.

```sh
python -m studies.telomere.fibrosis.replay --sources ~/.cache/telobench-fibrosis --download
```

Allow about 850 MB and many small HTTPS requests. Rerun with the same cache after an interruption. Omit the download flag for offline source verification. For an optional second indexed read, use a Python environment with pysam 0.24.1 and run `python studies/telomere/fibrosis/tabix_check.py ~/.cache/telobench-fibrosis`. It assembles temporary sparse files for htslib using the downloaded blocks. Neither replay uses participant records or model APIs.
