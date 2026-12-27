# 128,800 readings, 14 people

[Try the offline experiment](demo.html) · [Local analysis plan](PLAN.md) · [Archive rescore and biological models](results.json) · [Fresh XGBoost fits](trees.json) · [Precision check](precision.json) · [Split sensitivity](sensitivity.json)

**A model can appear to predict three-month telomere measurements even after the answers have been shuffled.** In this small public cohort, exact early fluorescence values repeat within a person. A split by reading leaves many of those values in both training and testing. The high scores did not carry over to people excluded from training.

This is an unranked, retrospective test of the measurement and forecasting layer of TeloBench. We found no reliable benefit from the paired biological response. The result does not address clinical benefit, telomerase activation, DNA copying fidelity or cancer incidence.

## First, rescore the archived predictions

[Luxton et al. (2021)](https://doi.org/10.3390/jpm11030188) studied 15 people, 14 with the three-month result. Each contributed 4,600 processed Telo-FISH readings in each of two early conditions, resting and challenged. The label was a single later mean per person in relative fluorescence units. The immediate post-treatment sample played no part here.

The [authors' archive](https://github.com/Jared-Luxton/radiation-therapy-machine-learning/tree/f782b48c4ca9766f49c1dc0345aa91438c66f1b7) accompanies their preprint. Figure 6D of the paper reports 0.931. Averaging the saved spot predictions by person gives **0.927**. We cannot establish that the files are the exact publication run. The [machine learning notebook](https://github.com/Jared-Luxton/radiation-therapy-machine-learning/blob/f782b48c4ca9766f49c1dc0345aa91438c66f1b7/notebooks/03_radiation_therapy_patients_data_MACHINE_LEARNING.ipynb) also omits people before fitting. In the one-person analysis corresponding to Figure 7, each panel scores all 14 people together. Only one was excluded from the fit. The notebook draws a separate full test split for those panels, so some readings from the other 13 people could even coincide with training rows. The omitted people are the clean comparison.

| People omitted per fit | Saved panels | Mean R² using everyone in each panel | R² using only omitted predictions | Omitted RMSE |
|---|---:|---:|---:|---:|
| 1 | 14 | 0.847 | −0.317 | 15.37 |
| 2 | 13 | 0.773 | −0.229 | 14.85 |
| 3 | 12 | 0.683 | −0.243 | 14.93 |

For each person, average their forecasts only from fits that excluded them. Then score the 14 predictions once. The larger omissions are overlapping groups in the archive, not all possible combinations. We validated every target against the mean of that person's follow-up readings. Predictive R² is one minus squared error divided by the sum of squared deviations from the observed overall mean. No subsequent slope or intercept adjustment. A negative value means more squared error than that constant, which is unavailable at forecast time.

The operational comparison uses the other 13 people's mean, giving RMSE **14.43** and R² −0.160. The one-person omission model's RMSE was 0.94 higher, with a paired 95% interval from −0.77 to +3.79. The new-person comparison is imprecise. We cannot rank the two forecasters confidently.

## A bound that needs no outcome data

We reconstructed the archived 25,760 test spots by matching each value within person and condition, respecting multiplicity. Seven decimal places uniquely resolve the CSV formats within each sample. A second implementation matches by nearest value within 0.00000001 using decimal arithmetic.

Across the 128,800 early measurements, **all 6,261 distinct intensities were confined to one person each**. A training dictionary keyed only by intensity returns the mean training label for a match and the global training mean on a miss. The label is repeated on every row for that person. Each person contributes the same number of training spots. Of all test spots, 25,345 match. No person has more than 51 misses among 1,840 spots.

Let mᵢ be the fraction of misses, yᵢ the person's label and μ the mean of the 14 labels. The person's average lookup prediction is (1 − mᵢ)yᵢ + mᵢμ. Its squared error is mᵢ²(yᵢ − μ)². Summing and dividing by the total variation bounds the fraction of error by the largest mᵢ². For **any nonconstant labels**, the lookup therefore achieves

    R² ≥ 1 − (51 / 1840)² = 0.9992317…

The lookup actually scored 0.999765. Removing the person's spots from training leaves zero matches. The lookup becomes exactly the other people's mean. The demo uses the worst miss fraction for everyone to illustrate the bound. It contains only made-up outcomes. The singular-value check in the replay gives a slightly tighter bound by taking account of centering. In 100 additional seeded stratified splits, the lowest simple bound was 0.99904. This sweep and the bound were added after scoring.

The bound applies to the lookup. It does not establish which shortcuts the authors' fitted models used. Exact values can encode technical features of a sample. The source code includes resampling during count standardization. These results do not distinguish preprocessing, acquisition and biological contributions to the precision pattern.

## A separate tree experiment

We trained new XGBoost models on just the early intensity and condition, following the omission notebook's 200 rounds, depth 7, learning rate 0.2 and squared error. We used a current CPU exact-tree implementation and a new fixed split. Every person contributed 80% training spots and 20% test spots in each condition. For unseen people we refitted 14 times, removing one person's entire training contribution before scoring their test spots. IDs were used only for splitting, assigning person labels and scoring.

| Inputs | Same people R² | Shuffled outcomes, same people R² | Unseen people R² |
|---|---:|---:|---:|
| As supplied | 0.923 | 0.871 (0.798 to 0.927) | −0.302 |
| Rounded to whole units | 0.109 | 0.076 (0.017 to 0.169) | −0.112 |

Shuffled columns show the median and range of 24 person-level permutations. We assigned each permuted outcome consistently to all spots for that person before refitting. One full-precision permutation matched or exceeded the observed score. These are stress tests, not estimates of statistical significance. Whole-unit rounding for trees was exploratory and used identical splits and permutations. Rounding alters the data and can remove real signal too. Grouping by person remains essential.

## Did the early challenge help predict the later result?

Each profile contains the mean, standard deviation and nine deciles. We added the change between the two early conditions to the resting profile. All ridge models were refit separately with standardized inputs. We chose regularization using inner leave-one-person-out error, repeating all scaling inside each fold.

| Person-level forecast | RMSE |
|---|---:|
| Mean of other people's outcomes | 14.43 |
| Carry forward resting mean | 19.75 |
| Ridge on resting mean | 14.93 |
| Ridge on resting distribution | 15.48 |
| Ridge on challenge distribution | 15.87 |
| Ridge on resting distribution and response | 14.93 |

The response model reduced RMSE by 0.55 relative to the resting distribution, with a 95% range from −1.18 to +1.84 for the reduction. Removing one person and completely refitting changed the direction in some cases. In 133 of 499 random pairings with nobody correctly paired, the model did at least as well as the real pairing. This tests sensitivity to pairing under the study's feature construction. It is a diagnostic because shuffling also changes the predictor distribution. The response model missed the criteria in the plan.

All intervals resample 14 people together across methods 10,000 times using fixed out-of-fold errors. Training sets overlap. These descriptive ranges exclude refitting uncertainty. The extra splits, model runs and omissions all reuse one cohort. A genuine replication needs independently collected data.

## Reproduce locally

Use Python 3.14 on Linux x86-64 in a clean environment. From the project root or extracted bundle run

```sh
python -m pip install -r studies/telomere/holdout/requirements.txt
python -m unittest tests.test_telo_holdout
python studies/telomere/holdout/replay.py ~/.cache/telobench-holdout --download --full
```

The replay checks hashes of five public CSV files, checks the plan, recomputes the scores and verifies the independent arithmetic. The full replay includes 78 new tree fits and can take several minutes. Skip --full for the archive, profile and lookup tests with NumPy alone. Omit --download for offline use after caching. Keep the cache private outside the repository. To check just the archive numbers without installing any Python dependencies after downloading the verified inputs, run

```sh
python studies/telomere/holdout/check.py ~/.cache/telobench-holdout
```

The [source license](SOURCE-LICENSE) accompanies the citation. The replay bundle excludes participant records and third-party notebooks. The research code has no effect on official scores.
