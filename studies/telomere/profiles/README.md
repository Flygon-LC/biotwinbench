# One prediction, two explanations

[Interactive demonstration](demo.html) · [Simulator](../../../biotwinbench/simulators/telomere_profiles.py) · [Original comparison](PLAN.md) · [Results](results.json)

**In 30 transplant pairs, the right cell labels ranked first among 24 assignments. Two models that put the shared fluctuation in different cell groups made identical predictions.** The first result suggests a pattern worth testing. The second shows why predicting the missing value cannot establish the source of that pattern. Neither the main model nor the follow-up checks met the stated standards. This retrospective analysis is unranked.

## What crossed studies

We trained on 356 adults with complete measurements in [Aubert et al., Table S1](https://doi.org/10.1371/journal.pgen.1002696), 75 fresh and 281 frozen. We tested in [Khan et al., Supplemental Table 2](https://haematologica.org/article/view/14602), 30 donor–recipient pairs measured 7–46 years after transplant. We used [the December 2026 PDF](https://haematologica.org/article/download/14602/81285), including the original printed values where the same recipient appears again. We used the first recipient row only. These are different studies with related assay practice. The public reports do not establish independence of laboratory effects or exclude any overlap in reference participants. Both sources have been examined in earlier TeloBench studies. The local plan hash verifies the specification used here. It cannot establish independent registration or concealment.

A signed difference is recipient minus donor at follow-up. Hide one such difference and infer it from the other three. The target is a missing measurement. No inputs are transplant-day observations. The groups are naïve-enriched T (N), memory-enriched T (M), B, and mature CD57+ NK/T (K, mapped to the paper's NK column). The gates need not correspond exactly. N and K can overlap because both select CD45RA+ in the training study. There are no granulocyte data for these pairs. The total lymphocyte measurement L never enters any of the four predictions.

The simulator pools within-sheet covariance, retaining 95% of each off-diagonal. It predicts each target with a weighted sum of the other readings. The weights minimize healthy residual variance subject to summing to one, so a common shift of all four groups passes through unchanged. A healthy intercept cancels when taking paired differences. We count each pair once in the resampling, including all four hidden values together.

| Comparison | Error, kb | Reduction in squared error with profile, 95% interval |
|---|---:|---:|
| Shift per cell group from other pairs | 0.772 | 25.6% [0.5, 46.3] |
| Average of three available groups | 0.745 | 20.2% [−1.6, 34.3] |
| Average with refitted offset | 0.733 | 17.5% [−17.3, 38.9] |
| Ridge tuned on remaining pairs | 0.733 | 17.5% [−2.1, 32.1] |
| **Healthy profile** | **0.666** | — |
| Same constraint without shrinkage | 0.659 | −2.1% [−7.5, 3.1] |
| Ordinary regression trained on healthy samples | 0.658 | −2.5% [−13.2, 11.2] |

Error is root mean squared error (RMSE) over equally weighted targets. Intervals use 5,000 paired resamples with healthy fits re-estimated by sheet. For transplant-fitted controls these are descriptive intervals using fixed out-of-fold predictions, so they omit uncertainty from refitting overlapping training splits. No correction for multiple tests. Rankings of transferred labels describe these 24 arrangements only. The cells are not exchangeable and a rank is not a significance test.

The profile beat the average on each individual cell type, with RMSE 0.846, 0.521, 0.731 and 0.502 kb for N, M, B and K. Its overall gain was at least 11.6% rounded across single-pair omissions. The gain was 20.7% after removing all four pairs flagged for age, repeated-reading or graph discrepancies in the earlier graft audit and 13.2% or 22.1% using only fresh or frozen training data. The average with offset and tuned ridge each outperformed the profile on at least one individual target. Recovery of the overlapping L measurement gave 0.350 versus 0.352 kb for the simple average. The L label assignment placed second. Neither comparison passed.

## Could the model just prefer less variable measurements?

[Post-scoring specification](SPECIFICITY.md) · [Full results](specificity.json)

Allow a common shift and unequal independent scatter. Estimate that scatter using the six variances of cell differences. Weighting by inverse variance captured 21% of the profile's improvement over averaging. The profile cut squared error by another 16.7% [2.3, 26.7] relative to that control. The unshrunk version's interval included zero. When input and output used entirely different cell labels, the gain fell to 13.8% [−1.1, 23.5] against zero and 11.0% [−15.5, 28.2] against a refitted mean. Different labels can still include some of the same cells.

## Why two explanations give one answer

[Post-scoring specification](ANCHOR.md) · [Fitted weights and fifth cell check](anchor.json)

Fit four independent noise variances plus a shared fluctuation affecting only N and K. Its estimated variance was 0.274 kb². Now give that same fluctuation to M and B instead. Both models fit the **same projected** six difference variances, with a residual norm of 0.043 kb² against the observed six. Neither is an exact description of the entire dataset.

Let u = (1,0,0,1) indicate the first pair. For a prediction with weights summing to one, let r be the target indicator minus its weight vector. Then the entries of r sum to zero. The contribution of the shared fluctuation to error variance is proportional to (r·u)². Replacing u by 1−u turns r·u into its negative. Squaring removes the sign. Thus every allowed prediction has the same model error variance under both hypotheses, so the best weights also coincide. On the printed pairs both score **0.66225 kb**. The conclusion is exact for this constrained reconstruction. It does not cover general regression, absolute levels or the full likelihood of the observed data.

A fifth group G outside both pairs gives a potential reference. If the only dependence beyond a shared shift is the extra N–K fluctuation, cov(N−M,K−G) estimates its variance and cov(M−N,B−G) should vanish. The M–B explanation reverses these roles. Both terms add to cov(N−M,K−B). Swapping N with K and M with B gives a second orientation. We tested this on the healthy data only.

After adjusting for age and sex, the first N–K estimate was 0.205 [0.101, 0.311] kb² in 270 frozen samples but 0.149 [−0.050, 0.366] in 75 fresh ones. The reversed M–B estimate was negative in frozen samples, −0.193 [−0.274, −0.115]. The simple factor assumptions are questionable. Granulocytes could share other signals, including with B cells. Neither location passed all checks. Repeating the same four-cell experiment at larger scale cannot resolve the algebraic ambiguity using only these contrasts. A more informative study would measure an additional group in the same pairs and validate the gate definitions independently.

Long-term survivors are selected. Family clustering and assay error may affect all contrasts. Nothing here demonstrates telomerase activation, polymerase fidelity, cancer protection or a safe way to change human aging.

## Replay

Use Python 3.14 in a fresh environment from the repository root or standalone extraction. The demo works offline without a build. All slider values are invented. The source workbook and PDF stay outside the replay bundle. Respect the original source terms, including the journal's noncommercial conditions.

```sh
python -m pip install numpy==2.5.4 xlrd==2.0.2 pypdf==7.4.2
python -m unittest tests.test_telo_profiles
python -m studies.telomere.profiles.replay ~/.cache/telobench-profiles --download
```

Remove the last flag for offline checks against pinned downloads. The study reuses the existing hematology and graft source parsers. To rebuild the standalone file, run `python -m studies.telomere.profiles.package TeloBench-profiles.zip`. A revised journal PDF may fail its digest and will need a source audit.
