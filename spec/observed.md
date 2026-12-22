# Observed developmental challenges

These three cases score reproduction of **grouped cross-validation statistics** on public human data. The observations include each fold's outcomes because solvers must compute validation errors. A fit may use only the other folds. Every prediction is out of fold. Public labels make this an open computational exercise, with no claim of prospective validation or protection from memorization. The only requested outputs are cohort statistics. They provide no individual predictions, causal conclusions or clinical guidance.

| Case | Unit kept together | Validation | Shortcut |
| --- | --- | --- | --- |
| `ont_real1` | Both cell pools from one embryo | Five folds of 15–16 embryos | Predict the training mean day |
| `ont_real2` | One autosome, including both maps and both age cohorts | Five folds of 4–5 chromosomes | Use only physical length |
| `ont_real3` | All matched tissues for one donor, inside a fixed donor block | Four folds of two blocks | Use the training mean for each tissue |

The seed shuffles whole units, assigns them round-robin and sets the expression feature count and XCI shrinkage penalty. Each case asks for five metrics covering multiple fits, so no single training panel or query is supplied to the generic regression controls. The numerical tolerances cover rounding in the computation, without implying comparable precision in the measurements. Exact inputs, task definitions, tolerances and source credits travel with each packet.

## Embryo expression

[Petropoulos et al., Cell (2016)](https://doi.org/10.1016/j.cell.2016.03.023) deposited [ArrayExpress E-MTAB-3929](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3929). The preparation script joins the 1,529 columns in the processed count matrix to the SDRF by exact sample name. It checks a one-to-one match, 88 unique embryos from the individual field and exactly one developmental day per embryo. The [study metadata](https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-3929) have no separate license or restriction. The [BioStudies licensing FAQ](https://www.ebi.ac.uk/biostudies/help/help.html) directs such deposits to the [EMBL-EBI terms](https://www.ebi.ac.uk/about/terms-of-use/), which preserve any original owner restrictions and impose no additional redistribution restrictions. The extract uses derived summaries and does not assume a CC0 waiver for this older deposit.

The 79 embryos with at least six cells contribute 1,497 cells. Counts of embryos at days 3 through 7 are 9, 13, 22, 18 and 17. Within each embryo, order cells by SHA-256 of the sample name and alternate them between two pools. In each pool sum counts by gene, divide by all counts in that pool across the full matrix, multiply by a million, take natural log after adding one and round to five decimals. Retain 24 fixed gene symbols listed in the script. No sample names, embryo identifiers, lineage annotations, pseudotimes or cell counts enter the prediction features.

The two pools share an embryo and are dependent. Each row is atomic during splitting. Rank features and estimate population standard deviations on training pools alone, selecting the seeded top 6–10 genes. Predict with a Gaussian distance kernel and score the average of both pool estimates per embryo. The check recomputes squared correlation ranks from raw cross-products and distances from inverse variances. Sampling, cell composition, treatment and study-specific expression patterns may all affect the scores. This split cannot establish performance in other laboratories or independence by parent.

## Recombination and age

The 22 autosomes are joined **only by chromosome number**. No genome coordinates are transferred between builds. The map study and the two maternal age cohorts are distinct.

- The T2T Consortium [CHM13v2.0 assembly report](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/009/914/755/GCF_009914755.1_T2T-CHM13v2.0/GCF_009914755.1_T2T-CHM13v2.0_assembly_report.txt) supplies factual lengths totaling 2,900,555,906 bp. [NCBI's distribution statement](https://www.ncbi.nlm.nih.gov/genbank/about/) preserves any submitter rights. The extract contains no sequence.
- © 2013 Bleazard et al., [Fine-scale mapping of meiotic recombination in Asians, Table 2](https://doi.org/10.1186/1471-2156-14-19), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Extract male and female cM from the combined Mongolian and Korean map. The male chromosome 9 cell is printed with a second trailing period. Parse it as 125.53. These are published map spans from an earlier study. T2T supplies only the physical length covariate.
- © 2011 Hussin et al., [Age-Dependent Recombination Rates in Human Pedigrees](https://doi.org/10.1371/journal.pgen.1002251), [supplementary file s008](https://doi.org/10.1371/journal.pgen.1002251.s008), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The article labels this Table S4, although the PDF footer says S3. Its two cohorts report mean maternal crossover counts below age 30 and at age 30 or older. The article explicitly includes 30 in the older group. Use the chromosome rows as printed. The four column sums are 42.71, 36.57, 40.34 and 40.40, whereas the separate Autosomes row gives 43.07, 38.04, 40.10 and 40.63. Exclude that row, flags and p-values. No reconciliation is assumed.

For each cohort predict the older-minus-younger contrast from physical length, then add the female-minus-male map span. The main fit residualizes span against length. A separate check solves the two least-squares systems with pivoted elimination. Skill can be negative. The same families can contribute to several chromosomes, so only chromosomes are held out. The 22 ecological comparisons cannot estimate an individual's age effect or identify a biological mechanism.

## GTEx X-inactivation skew

[Werner, Hover and Gillis (2024)](https://doi.org/10.1038/s41467-024-53449-1) published source data in [gillislab/cross_mammal_xci v1.0](https://doi.org/10.5281/zenodo.13774727). The [Zenodo record](https://zenodo.org/api/records/13774727) credits JonathanMWerner, John Hover and John Lee and lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This extract uses their published GTEx summary estimates. It involves no controlled GTEx access, raw reads, variant records or individual genotypes.

Use the `human_skew_and_stats_df` object in `R/data_for_plots/all_x_and_auto_skew_and_stats_df.Rdata`. Its 5,046 observations cover 334 donors. For this exercise retain rows with at least ten informative sites and average repeated skew estimates for each donor and tissue. Round these averages to integer millionths. Sort the 231 donors with qualifying Whole Blood estimates once by SHA-256 of the source donor key and assign them round-robin to eight blocks **before** pairing blood with each of eight tissues. Of these donors, 203 contribute at least one matched pair. The 1,079 pairs overlap across tissues and must not be treated as independent people. A missing match contributes nothing.

Only six integer summaries per block and tissue are released, with at least ten contributing donors in every cell. These are count, sums of blood and tissue skew, sums of both squares and sum of products. Sum the six training blocks before centering, undo the scaling and fit each tissue slope with shrinkage towards a common within-tissue slope. The main score uses centered sums of squares. The check expands squared errors directly from raw moments. The statistic concerns the magnitude of XCI imbalance. It cannot distinguish parental direction or establish gene-specific escape. Inclusion and tissue availability may affect the association.

## Reproduction and checks

The generated [data module](../biotwinbench/challenge/data/__init__.py) is packaged as Python literals. Runtime and tests use the standard library only. [The preparation script](../scripts/prepare_observed.py) pins the six processed input URLs and their SHA-256 digests, verifies every cached file and rebuilds the module. It needs network access for missing sources and two optional readers. To check the existing extract in a separate environment, run the following commands from the repository root.

```sh
python3 -m pip install pypdf==7.4.2 pyreadr==0.5.9
python3 scripts/prepare_observed.py --check
python3 -m unittest discover -s tests -p test_challenge_observed.py -v
```

Without `--check` the script regenerates the module. The default temporary directory is removed automatically. An optional `--cache` directory outside the repository retains the processed source files, which include research identifiers. Never bundle the cache. The expected extract SHA-256 is `4db79227d4e9194703cac6fa45c3829d8e5f8da0d6dee8f9dc4c575a6dc2d045`.

[Offline checks](../tests/test_challenge_observed.py) verify that every group appears in exactly one held-out fold, compare all targets against independent numerical results, reject the three shortcuts, test the extract hash and exercise packet grading. For the reference seed, direct computation from donor-pair residuals before aggregation reproduced the XCI scores. The grouping of the source donors must be audited during regeneration because no donor keys are retained in the packaged tables.

## Parental age sensitivity bounds

The fourth case, `ont_real4`, uses the same chromosome lengths and sex-specific map spans. The published estimates for annual changes in de novo mutation counts and their marginal 95% intervals come from the abstract of [Jónsson et al. (2017)](https://doi.org/10.1038/nature24018). The paternal estimate is 1.51 with endpoints 1.45 and 1.57. The maternal estimate is 0.37 with endpoints 0.32 and 0.43. These are separate population summaries from a study of 1,548 Icelandic trios.

The case asks for bounds on a hypothetical reallocation of those totals. Physical length shares and map shares define a feasible set by assumption. The assigned chromosome weights remain unidentified. Intervals for the two slopes form a sensitivity rectangle without a joint coverage interpretation. The solver must conserve the total allocation and give tight bounds across the entire set. A greedy allocation and a dual calculation check each other. This case has mathematical scope, separate from the three cross-validation exercises.
