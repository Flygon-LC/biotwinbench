# TeloBench · When a better model still loses

[Open the offline demo](demo.html) · [Original local plan](PLAN.md) · [Follow-up plan](MIXTURE.md) · [Results](results.json) · [Error breakdown](mixture.json)

**A mutation count improved predictions relative to one regression when we mixed cell groups. Simply predicting equal telomere lengths had lower average squared error in both studies.** Matching cell groups removed the consistent gain against regression. The test did not pass. This retrospective study contributes no leaderboard points.

We asked how well we could predict the difference in log telomere length between two blood cell colonies from the same donor. Each study alternately served as the training and test set. The reference regression used sequencing depth and the total number of substitutions. We added the count of C to T substitutions at CpG sites, constraining its slope to be nonpositive. All slopes and penalties were fit anew on the source study. We used sequencing estimates of length from the same sampling period. This cannot measure telomerase activity, polymerase fidelity, future shortening, cancer risk or the effect of an intervention.

## Which comparison matters?

Positive numbers mean a reduction in mean squared error. Brackets give paired 95% percentile intervals from 10,000 resamples of test donors, conditional on fitted predictions. These intervals exclude model selection, training and source uncertainty. Only nine and seven donors contribute. All pairs within a sampling group get equal weight, groups within a donor get equal weight, and every donor counts equally.

| Test study | Cell groups | Colonies | vs. depth and total | vs. equal lengths |
|---|---|---:|---:|---:|
| Leukemia | Matched | 822 | −3.69% [−9.44, 3.32] | −2.88% [−10.61, 6.03] |
| Lymphocytes | Matched | 704 | +1.68% [−3.77, 3.18] | −12.60% [−20.16, −2.16] |
| Leukemia | Mixed | 830 | +6.52% [2.37, 9.91] | −8.23% [−18.77, 2.54] |
| Lymphocytes | Mixed | 717 | +8.68% [4.57, 10.75] | −37.56% [−44.42, −19.91] |

The primary test matched cell groups and required at least three colonies per group. Mixing groups was a sensitivity check that retained the other sampling restrictions. It also changed the eligible samples, training and pair weights.

### Fixed sample check

After scoring, we mixed the groups again using only the 822 and 704 primary colonies. Holding these new predictions fixed, we split each model's squared errors into variation within labels and variation between label means. For a residual vector e in an outer group of n colonies, mean squared error over distinct pairs equals twice the sample variance of e. Subtract each label's mean residual to get the within contribution. Replacing each residual by its label's mean gives the between contribution. The two add up exactly. Scoring same-label and different-label pairs separately answers a different question.

| Test study | Distinct pairs | Error reduction vs. depth and total | Share of savings between label means | vs. equal lengths |
|---|---:|---:|---:|---:|
| Leukemia | 16,738 | 5.41% | 79.4% | −7.79% |
| Lymphocytes | 62,227 | 7.95% | 71.1% | −35.91% |

The shares are descriptive. Only three leukemia donors had multiple labels in a sampling group in this check. Models using labels, depth and total, refit within each cohort while holding out one person at a time, got worse on average after adding CpG counts by 1.50% and 1.16%. A labels-only fit reduced error versus equal lengths by 27.35% [−1.10, 33.71] in lymphocytes. This comparison uses other people from the target study and cannot establish transfer across studies.

### Other checks

* With matching, one of nine leukemia donors and six of seven lymphocyte donors benefited over depth and total. Holding out one person at a time within each study and retuning on the others gave −1.25% and −1.34%. No gain cleared the planned two-study threshold.
* Compared with unconstrained fits using the same inputs, the constraint tied in leukemia and lost 4.87% in lymphocytes. Among 24 substitution contexts in lymphocytes, the focal class placed 19th. Shuffling residuals increased error in 91.0% and 97.1% of trials. A shuffle sensitivity check alone cannot show specificity.
* Clipping lengths to 1–15 kb changed the leukemia gain to +0.64%. Changing the lymphocyte count definition also changed the other study's result because its model trains on lymphocytes. The proxy and sample selection matter. Shared clonal history, sequencing artifacts, cell composition and small numbers limit interpretation.

## Sources and replay

[Kamizela et al., 2025](https://doi.org/10.1038/s41586-025-08817-2) provide [834 colony summaries](https://github.com/nangalialab/CML/blob/099112553558356593f025a453319ab8f36775dc/data/per_sample_statistics.n834.csv). We matched patient, sampling age, sequencing run and BCR::ABL1 status. [Machado et al., 2022](https://doi.org/10.1038/s41586-022-05072-7) provide [717 colony summaries and substitution counts](https://github.com/machadoheather/lymphocyte_somatic_mutation/tree/97ca0dcb0b75ab36324d95438e608a0c3ae60dde). We matched donor, tissue and cell type. Source studies and earlier published associations informed this exploratory question.

The Machado context matrix covers 394,575 of 787,593 listed single-base substitutions. Its six class counts match the C and T reference calls in all 717 colonies. The published raw totals sum to 788,376 and match the listed substitutions in 685 colonies. We scaled the fraction observed in the matrix by the adjusted total. We also tested matrix counts alone and the subset with matching totals. The reason for the coverage difference remains uncertain. No variant positions enter the model.

Use the public files under their source terms. Keep downloads private. From the repository root, in Python 3.11 or newer with NumPy, run the following commands. The downloaded files are checksum verified. Omit the download flag for subsequent runs.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python3 -m studies.telomere.colonylink.evaluate "$data" --download --check
python3 -m studies.telomere.colonylink.mixture "$data" --check
python3 -m studies.telomere.colonylink.demo --check
python3 -m unittest tests.test_telo_colony
```
