# Can local telomere length predict the distribution of structural changes?

[Interactive test](demo.html) · [Main plan](PLAN.md) · [Scores](results.json) · [Hindsight check](CEILING.md) · [Limits](audit.json)

**A model that already knew the chromosome and broad telomere patterns got worse when we gave it both local length measurements.** In 20 human brain tumors, local length raised squared error by 2.94%. Even if we had chosen the best five coefficients after seeing every outcome, that particular correction to the fixed baseline could have removed at most 1.18%. Mismatched length assignments often did as well.

This is a retrospective test of contemporaneous measurements in IDH-mutant astrocytomas. It tells us little about earlier events, healthy aging or individual risk. It cannot distinguish an effect of short telomeres from a consequence of tumor evolution. It does not measure polymerase accuracy or answer whether changing telomerase activity would be safe. The experiment contributes no points to BioTwinBench.

## Public evidence

The [source preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC13131789/) reports relationships between particular complex event signatures and the extremes of allelic telomere lengths. We saw that finding before writing the plan. The [authors’ public summary tables](https://github.com/barthel-lab/telomere-SV-analysis/tree/bc79a9f2d7fd44750bbd362a3afc50b3a994a635/plots) let us test whether arm means improve predictions for a different, broader endpoint. The detailed Synapse tables require an account. We used only the public CSV files. These results do not adjudicate the paper’s specific associations.

* [Figure 4 table](https://github.com/barthel-lab/telomere-SV-analysis/blob/bc79a9f2d7fd44750bbd362a3afc50b3a994a635/plots/fig4/supplmentary_Telomere_Table.csv) gives 831 sample-arm means across 20 tumors. Only the mean varies between arms within a tumor. We recompute each tumor’s overall median and median absolute deviation across its log arm means.
* [Figure 2 table](https://github.com/barthel-lab/telomere-SV-analysis/blob/bc79a9f2d7fd44750bbd362a3afc50b3a994a635/plots/fig2/supplmentary_SV-rate-prop_Table.csv) gives 2,220 arm-class records. Divide the count by the rate to recover the fixed size in Mb of each arm. All ratios on the same arm agree within 0.00000001 Mb. No count or rate is a predictor in the primary baseline. A missing class row means zero **reported** calls. Unequal callability remains possible.
* Sum all five classes for each arm. A rearrangement can involve multiple arms. For each complete pair, predict log(1 + calls per 100 Mb) on the p arm minus the same quantity on the q arm. Retain 309 pairs after excluding the five acrocentric autosomes. Keep a tumor entirely out of training, including when selecting penalties. Each tumor gets equal weight, then each of its eligible chromosomes gets equal weight.

## Results

Positive numbers mean lower squared error after adding local lengths. Ranges resample whole tumors together 10,000 times at fixed predictions. They omit fitting uncertainty. The 309 chromosome pairs are clustered within 20 tumors.

| Comparison | Pairs | Main regression | With rates elsewhere in tumor |
|---|---:|---:|---:|
| Primary | 309 | −2.94% [−7.40, +0.55] | −4.19% [−9.23, −0.30] |
| Include all autosomes | 392 | −4.96% [−10.77, −1.02] | −4.90% [−10.58, −1.05] |
| Require calls on both arms | 289 | +0.74% [−5.21, +6.38] | −6.02% [−11.24, −1.28] |

The primary regression knows the chromosome, arm sizes, global length summaries and typical lengths at the same locations in training tumors. The conditional regression adds the mean signed and absolute rate contrasts from all other eligible chromosomes in that tumor. Only this comparison uses other rates. Both extensions add the two tumor-centered log lengths, their squares and product. Each regression has an intercept, training-only scaling and its own penalty selected on five tumor folds. We weight folds equally and tumors equally inside each fold.

The primary baseline had MSE 0.782 compared with 0.958 for predicting no difference. Adding local lengths yielded 0.805, or 0.801 after interchanging the lengths of the two arms at evaluation. Assigning the length pairs randomly to other chromosome positions within each tumor, allowing fixed points, matched or improved on the correct assignment in 577 of 999 random draws. The corresponding count in the conditional test was 611. No single test tumor omission gave an improvement over either control. **The main test failed.**

| Secondary class | Main regression gain | Conditional gain |
|---|---:|---:|
| Deletions | −2.12% | +0.38% |
| Insertions | −2.46% | −1.92% |
| Breakends | −2.99% | −2.39% |
| Duplications | −2.31% | −2.59% |
| Inversions | +0.004% | −2.15% |

Each class was fitted separately. The results file gives the full ranges. Arrays for MSE and direction accuracy follow the order zero, reference, linked, swapped. Direction gives half credit for ties. The class tests are descriptive without multiplicity correction.

## How much would different weights help?

After scoring, we gave an optimizer every answer. Holding baseline forecasts fixed, we solved for an additive adjustment by weighted least squares. The unrestricted correction using the five local features could remove 1.18% of error, below the 2% threshold. A correction using only the log length difference could remove 0.33%. Centering the five terms within each chromosome first raised the five-term figure to 1.29%. None of these numbers bounds gains from other measurements or model classes.

Refitting the five coefficients after randomly moving the local pairs around each tumor did at least as well 576 of 999 times. For a simple blend of the two held-out predictions, even the best weight in hindsight removed less than 0.001% of squared error. The slider evaluates the exact quadratic error curve from the two sets of predictions. The audit also independently solves the nested regressions with augmented least squares.

## Replay

From the repository or unpacked folder use Python 3.14 and NumPy 2.5.4 in a virtual environment. The first replay checks plan hashes, score identities and the demo offline. The full replay downloads the two pinned public summary tables to your private cache, verifies the file hashes and rebuilds every analysis. Repeat without the download flag to use local copies. The ZIP contains only code, documentation and aggregate results. Respect the original source terms.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
python -m pip install -r studies/telomere/breaks/requirements.txt
python -m unittest tests.test_telo_breaks
python -m studies.telomere.breaks.replay
python -m studies.telomere.breaks.replay ../breaks-input --download
python -m studies.telomere.breaks.replay ../breaks-input
```
