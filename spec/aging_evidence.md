# Human tissue markers and simulated senescence

In the default run, simulated senescent site fractions are higher in the older age bands for skin, kidney, liver and the immune system. **Any strictly increasing curve with adequate numerical separation could give the same result.** The five eligible human contrasts all point upward, and both skin comparisons reuse one model trajectory. They offer little evidence about whether the model gets the mechanisms, tissue differences or magnitudes right.

## What the measurements capture

[Idda et al. (2020), *Survey of senescent cell markers with age in human tissues*](https://www.aging-us.com/article/102903/text) measured the percentage of cells positive for each of two proteins, p16 and p21, in sampled regions. They studied different donors in different age groups, with just five cores per tissue and group. The measurements do not establish whether the same cells expressed both proteins, how long a state lasted or whether cells secreted inflammatory factors. Cell composition, marker specificity, donor selection and the small samples all limit inference.

The model assigns tissue sites to mutually exclusive states, including vacancies. For one descriptive question we add the fractions of sites in the transient and persistent senescent states. Does this combined quantity move in the direction of a measured marker? This assumes the two quantities might move together across broad age bands. The model has no observation equation for either stain. We never map p16 to persistence, map p21 to transience, add the two stains, compare their levels with site fractions or infer SASP activity.

## Selection and uncertainty

The [offline fixture](../biotwinbench/simulators/aging_evidence.py) covers both markers in 12 sampled regions. It uses the middle-aged and old ranges in Table 1 because most young ranges extend below the model's starting age of 20. Table 2 supplies each group's fold difference from the young group for that marker and region. These rounded values preserve the source scale for inspection. Neither value enters the model.

Only a bracket explicitly connecting the middle-aged and old groups in [Figures 1–9, pp. 4055–4062](https://www.aging-us.com/article/102903/pdf#page=4) qualifies a contrast for a direction. We transcribed the figure symbols as upper bounds on the reported p-values. The captions describe one-way ANOVA with Tukey adjustments where applicable. These thresholds supply neither exact p-values nor confidence intervals for the fold differences. The two pancreatic regions have no dedicated model counterpart, so Figure 1B remains descriptive even with a bracket.

| Panel | Sample and marker | Middle ages | Older ages | Older vs middle | Model system |
|---|---|---:|---:|---|---|
| 2A | Epidermis p16 | 41–46 | 70–90 | Higher, p < 0.05 | `integumentary_sensory` |
| 2D | Dermis p21 | 41–46 | 70–90 | Higher, p < 0.01 | `integumentary_sensory` |
| 3B | Renal cortex p21 | 41–50 | 71–79 | Higher, p < 0.05 | `renal` |
| 4A | Liver p16 | 41–54 | 70–84 | Higher, p < 0.01 | `metabolic_hepatic` |
| 6A | Spleen p16 | 41–48 | 70–83 | Higher, p < 0.05 | `immune_hematopoietic` |

The mappings are approximations. In particular, splenic cells cannot represent an entire immune system, and the two skin layers have no separate model states. The survey supplies no reproductive tissue observation. No comparison uses ages beyond the observed bands.

The study does not list individual donor ages. To avoid guessing their distribution, the evaluator checks every integer model age in each inclusive range. It reports a higher model direction only if the minimum older value exceeds the maximum middle-aged value. The reverse separation gives a lower direction. Overlapping ranges, ties and boundary values equal within Python's default `math.isclose` tolerance are unresolved. This is a sensitivity check for unknown age weights. It quantifies neither donor variability nor model uncertainty.

## Results that complicate the interpretation

- Idda Figure 3A marks a young-to-old difference for renal p16. It gives no such bracket for the chosen middle-to-old contrast. Figure 5B reports a nonsignificant colon p21 trend. In Figure 8 the authors found no clear age increase for either lung marker and noted nonspecific p21 background. Unmarked contrasts remain unassessed even if their sample means differ.
- Idda Figure 9 reports neither stain detected in skeletal or cardiac muscle. The fixture uses null values for those measurements. In a different human skeletal muscle sample, [Zhang et al. (2022), Figure 7b–c](https://doi.org/10.1038/s43587-022-00250-8), observed more p16-positive nuclei in older adults, with five participants per age group for that analysis. Nondetection cannot establish zero senescent cells.
- [Park et al. (2024), Figures 1 and 3 and Supplementary Figure 1](https://www.nature.com/articles/s12276-024-01354-4) reported no significant overall age difference in p16 staining across their human tissue survey. Single-cell RNA analyses in colon showed differences concentrated in immune cells. Protein staining and transcript detection measure different quantities. We retain these studies as context without pooling their endpoints.

The comparison was inspected during development. It offers no independent validation, causal inference, model ranking or objective for parameter fitting.

## Reproduce offline

```python
from biotwinbench.simulators import aging, aging_evidence

report = aging_evidence.compare(aging.simulate())
for row in report["comparisons"]:
    print(row["panel"], row["tissue"], row["marker"], row["reason"] or row["status"])
```

The report keeps all 24 rows, including the reason for each skipped comparison. A trajectory must start at 20 with consecutive integer ages. Incomplete age bands are skipped. Explicit scenario changes or injuries suppress comparisons because the survey provides no corresponding perturbations. A trajectory supplied without scenario metadata is assumed to be an unperturbed baseline. Missing or invalid site fractions in a compared window raise `ValueError`.

The adapted age ranges, group summaries and figure annotations are credited to [M. Laura Idda et al., *Aging* 12, 4052–4066 (2020)](https://doi.org/10.18632/aging.102903), licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The selection rule, model mappings and direction check are ours.

## Can the model reproduce organ function at different ages?

The [audit](../evals/aging.json) also checks the shape of two organ trajectories against measurements from people. It shows a clear failure in early adult muscle function. Simulated grip is higher at age 20 than at 30, while the medians in both human groups are lower at 20. The model begins adult lean mass loss immediately and misses the observed rise toward peak strength. Apparent agreement at age 80 can obscure that discrepancy.

- [Dodds et al. (2014), Table 2](https://doi.org/10.1371/journal.pone.0113637) report grip strength in 12 British studies. We use the 50th centile in kilograms for each sex. Measurements include different devices and protocols. The model has one effective muscle compartment and one grip calculation.
- [Fenton et al. (2018), Table 1](https://doi.org/10.1186/s12882-018-1126-8) report mean measured glomerular filtration in 2,974 prospective UK kidney donors. Ages 20 and 30 share the published 20–34 bin. The simulation already declines between those two ages. Their measurements are indexed to 1.73 m² body surface area. The simulator's filtration proxy has no body surface adjustment. We do not compare the raw levels.

For each series independently, the audit divides values at ten-year intervals from 20 through 80 by the age-30 value and multiplies by 100. It reports the simulated index minus each human index. The difference at 30 is zero by construction. The model has no matching sex strata. Comparing the two human series separately avoids assuming a population mixture. Indexing cannot remove differences in cohort, measurement, body size or selection. Neither cross-sectional profile measures change within the same person.

The [audit code](../biotwinbench/simulators/aging_audit.py) adapts the age points and calculates the indices. Source tables are credited to Robert M. Dodds and colleagues, *PLOS ONE* 9, e113637 (2014), [CC BY](https://creativecommons.org/licenses/by/4.0/), and Anthony Fenton and colleagues, *BMC Nephrology* (2018), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
