# Same person, different signal

[Open the interactive comparison](demo.html) in a browser. It runs locally without a server, network or JavaScript. This unranked TeloBench study tests a prediction made from paired samples. The analysis is retrospective.

**The result changed sign when we switched the blood measurement.** A frozen model estimated a tumor’s relative telomeric DNA content better with a blood reading measured by the same method. Using exome sequencing for blood made that model worse than omitting blood in both test groups.

## What stayed fixed

We trained on 1,435 primary tumors and their matched comparison samples across 17 non-US projects from [PCAWG](https://doi.org/10.1038/s41467-019-13824-9). The comparison sample in training need not be blood. We tested on the [TCGA replicate tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC5571729/) with [PanCanAtlas covariates](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018). Each test compares the same people, tumor readouts, fitted coefficients and reference predictions while changing the blood readout. The two groups come from one publication. Previous TeloBench analyses used some of the same public data.

The replicate inventory contained 1,312 comparisons for 1,207 people. We checked the specimen records and reported ratios, kept one pair per person, required the covariates and kept groups of at least ten. When both genome methods were available, whole genome took priority. The test sets below are disjoint.

| Tumor method | People | Blood measured the same way | Blood measured by exome |
|---|---:|---:|---:|
| Whole genome | 470 | +8.10% [1.87, 14.23] | −11.52% [−19.79, −4.49] |
| Low-pass genome | 606 | +17.77% [11.13, 24.07] | −10.92% [−18.68, −4.30] |

Positive numbers mean less squared error than a separately fitted model using age, sex and genomic context without blood. Context includes tumor purity, ploidy, genome doubling, mutation burden and an assay-dependent proxy for genomic disruption. The outcome is rank within a disease and center group, with equal weight per group. Predictor ranks need a batch of samples. This test cannot yield an absolute length for one person. The accuracy changes are relative percentages of error, not leaderboard points.

Brackets give paired 95% percentile intervals from 2,000 draws over training projects and test diseases with ridge refits and fixed batch ranks. The archive also includes a person-level resampling check with fixed predictions. In a direct comparison against the same-method model, the swap increased error by 21.34% [12.68, 31.15] and 34.89% [21.84, 50.68]. These percentages use a different denominator.

**The primary cross-method test failed.** Adding exome blood improved 2 of 19 whole-genome groups and 0 of 10 low-pass groups. Boosted trees also lost about 10% in both. Learning the cross-method relationship anew on the other TCGA group gave essentially zero improvement. That distinction matters. The unfavorable result is about transporting this rule. It does not show that exome measurements are universally harmful or that the same-method signal is purely technical.

## Did a biological connection help?

We reused the donor model from [GTEx tissue data](https://pubmed.ncbi.nlm.nih.gov/32913074/). The coefficient estimated on 482 training donors was 0.168531. We fixed it and predicted the relative telomere content of non-tumor solid tissue from blood, tumor and demographics in 244 TCGA donors. We trained the adjustment terms on other diseases, withholding each of ten diseases in turn.

Adding the blood signal reduced error 6.39% against the tumor and demographics model in aggregate, improving 10 of 11 groups. It beat all 999 within-group shuffles. The interval from resampling people was +1.73% to +10.55%. Deleting diseases and refitting widened the jackknife interval to −0.37% to +13.16%. A simple blood weight of 0.2 did slightly better. All three tissues used the same method and center. The separate cross-method check had just 33 donors in four groups. **We cannot attribute a reliable advantage to the simulator.**

## Additional tests and failures

Each row links the local analysis plan and aggregate output. The later questions were informed by earlier results. The plans were locally hashed, with no outside registration or adjustment for multiple comparisons. People can recur across tests. Do not pool the counts.

| Question | Result |
|---|---|
| [Original transfer](PLAN.md) · [scores](results.json) | The reversal held with both uncertainty calculations. Exome blood also failed to add a consistent gain when the tumor’s exome reading was known. |
| [Two genome methods](THIRD.md) · [scores](third.json) | In 87 people, both directions had intervals spanning zero. In 88 measured three ways, low-pass blood beat exome blood by 18.60% but improved only 0.03% over omitting blood. The grouping thresholds differ. |
| [Tumor to blood ratio](RATIO.md) · [scores](ratio.json) | Adding the exome ratio improved prediction of the whole-genome ratio by 3.94% but lost 4.91% on low-pass and 2.62% on 347 additional donors. |
| [Hidden solid tissue](TISSUE.md) · [scores](tissue.json) | The GTEx connection did not beat the simple blood controls convincingly. |
| [Measurement disagreement](DISAGREEMENT.md) · [scores](disagreement.json) | After inspecting the earlier correlations, we asked whether the difference between two comparison-sample ranks predicted the corresponding tumor difference. Error fell 15.24%, 19.24% and 10.80% versus context and the mean comparison rank. Using the two ranks directly worked about as well. |
| [Remaining donors](LAST.md) · [scores](last.json) | In 113 previously excluded donors, using the mean reading alone as the control, improvement was 3.56% [−13.86, 16.92]. Only 8 of 18 groups improved. This smaller test could not confirm the gain. |

Disagreement is between measurements taken by different methods, with no passage of time implied. Sample handling, center, sequencing, biological differences and noise can all affect the readings. The results cannot identify their shares. A stronger test would use a separate cohort with independent measurements of the same tissues and a later outcome, with the control models and cross-method comparison fixed in advance. These data do not establish telomerase activity, polymerase fidelity, cancer risk or safe intervention.

## Replay

In a clean Python 3.14 environment from the project root or extracted archive, run

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 scikit-learn==1.10.0
python -m unittest tests.test_telo_replicate
python studies/telomere/replicate/replay.py ~/.cache/telobench-replicate --download
```

The first run needs public source tables. Keep the private cache outside the project and follow each source’s terms. Remove `--download` for a local replay with the verified files. The ZIP includes code, plans and aggregate results only. Run `sha256sum -c SHA256SUMS` from the extracted directory to check the files. The second solver in [audit.py](audit.py) checks 32 losses with pairwise ranks and least squares. It shares extraction and cannot detect every source error. The replay also checks the rendered page. No official score changes.
