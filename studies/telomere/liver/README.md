# Which liver sample helps?

[Interactive results](demo.html) · [Transfer plan](PLAN.md) · [Cross-organ plan](HOST.md) · [Event plan](EVENTS.md)

**The ratio failed the test against clinical information.** A nearby liver sample looked more useful than the tumor reading. Its improvement was uncertain, and changed sign under a harder comparison. A rule learned in diseased lung pointed in the opposite direction. We found no reliable gain from linking the two tissues.

This is an unranked, retrospective extension of the TeloBench simulator. Its [observation model](../../../biotwinbench/simulators/telomere_liver.py) predicts relative event ordering. It cannot forecast absolute survival, measure telomerase activity or DNA copying errors, establish treatment effects or determine whether extending telomeres would be safe.

## 1. Move a published rule between studies

[Lee et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5293416/) compared tumor telomere length with that in nearby tissue from 162 Korean patients with hepatocellular carcinoma. Their Table 3 gives a mortality hazard ratio of 1.746 for the group with a longer relative reading. We took the direction from their results text. They divided readings at their mean of 3.97.

[Yang et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0166828) reported no clear adjusted association with survival in the US. Their [public analytical dataset](https://doi.org/10.1371/journal.pone.0166828.s001) covers 126 people, of whom 114 have survival information and 79 recorded deaths over all available follow-up. We interpreted follow-up as months from diagnosis, consistent with the published mean of six years. People who had begun treatment before tissue donation were excluded by the original investigators. We lack exact tissue dates. Starting at month six reduces overlap with initial care but cannot guarantee that all samples preceded that date.

We kept 103 people followed beyond six months, with 45 deaths through month 60. **None crossed 3.97.** A literal application leaves everyone in one group. Instead, we transferred the published hazard ratio and the method of setting the cutoff. We estimated the arithmetic mean of the ratio in the US training batches only. This tests a transported contrast with local calibration, not the full Korean clinical model. Time origins, measurements, study periods, treatments and covariates differ.

We compared each death through month 60 with patients on the same laboratory plate observed strictly longer. A censored observation could be the longer observation. We omitted ties. There were 260 comparisons from 10 contributing plates among 13 in total. We held out the entire plate in each test. We could learn the cutoff from eligible training measurements even when a plate had no comparable deaths.

For a pair we divided the first rate by the sum of both relative rates. We then refitted a clinical correction to the residuals without using the held-out outcomes. This approximation assumes comparable censoring and proportional hazards for the starting probability. The clinical control starts at even odds. The clinical features were age, sex, study, stage, tumor size, grade and missingness indicators. We used ridge regression on feature differences with fixed penalty 0.1, then clipped probabilities. Score is mean squared probability error. Gain equals 100 times one minus model error divided by clinical error. Higher ordering agreement is better. Tied predictions receive half credit.

| Model | Error | Correct ordering | Gain vs clinical, 95% range |
|---|---:|---:|---:|
| Even odds | 0.2500 | 50.0% | — |
| Ratio rule alone | 0.2343 | 59.4% | — |
| Clinical | 0.1937 | 70.0% | — |
| Clinical with Korean contrast | 0.2034 | 68.1% | −5.00% [−14.45, +5.31] |
| Clinical with locally fitted log ratio | 0.1966 | 68.5% | −1.48% [−7.95, +2.00] |
| Clinical with tumor tissue | 0.1927 | 66.9% | +0.54% [−8.34, +10.11] |
| Clinical with nearby tissue | 0.1835 | 70.0% | +5.28% [−5.63, +15.95] |
| Clinical with both | 0.1860 | 71.2% | +4.00% [−11.00, +16.28] |

The Korean contrast alone gained 6.29% [0.83, 12.07] over even odds. Adding it to a refitted clinical model increased error in every single-plate deletion. This remained a loss with earlier and later entry, different horizons, a richer clinical model, penalty changes and scoring all 3,519 comparable pairs across plates while excluding both test plates from every fit. The combined model lost 1.36% to the nearby-only addition. Adding a product of the two log readings lost another 0.16%.

**Source check.** The reported ratio disagrees with the quotient of the two supplied measurements for one person, allowing 0.0001 in log units. We cannot determine why. Recomputing the ratio changed the main gain to −3.71%. Removing that observation gave −4.63%. Reassigning nearby samples within plates and refitting gave permutation tails of 0.879 for the reconstructed contrast versus clinical and 0.050 for both tissues versus tumor. [Full scores and sensitivities](results.json).

## 2. Test the nearby reading against a rule from another organ

After seeing the main results, we fit one slope on whole-lung measurements from [34 Dutch patients with pulmonary fibrosis](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0189467). The same 60-month ordering procedure used death or last follow-up from diagnostic lung biopsy. We interpret the ambiguous status column as death, consistent with the published group survival medians. This study was already analyzed in TeloBench. The slope for log T/S, the ratio of telomeric DNA signal to single-copy DNA signal, was −0.158 [−0.361, +0.076]. Shorter lung readings went with earlier deaths on average. This is an uncertain slope in a different disease and tissue.

Using the frozen lung slope for the nearby measurement and refitting the clinical residual in each liver training set raised error by 13.20% (gain range −39.98% to +3.74%). The sign stayed unfavorable in every sensitivity. The reversed slope scored better on these data, which does not validate a reversed biological mechanism.

The nearby measurement alone added 5.28% to clinical with a locally estimated slope. Only 13 of 999 within-plate reassignments matched or beat this gain (corrected tail 0.014). That tests whether the sample match matters, including possible confounding. It does not establish the size of the gain in another population. Against the clinical model with just the telomere or just the reference-gene assay channel, gains were 4.69% [−2.63, 11.41] and 6.77% [−2.93, 16.22]. Rebuilding the within-plate contrast from both threshold cycles reproduces the nearby score because the plate correction cancels. The log contrast differs by less than 0.00000001 from rounding. [Cross-organ results](host.json).

## 3. Count each death once

Early deaths can occur in many pairs. We refitted stratified Cox models from scratch on other plates and scored each death once among those still under observation on that plate. Risk sets include tied exits using the Breslow convention. Gains are natural log units per event over equal probabilities. Larger values are better. Both the weighting and the estimator change here.

| Penalty | Clinical | Clinical with nearby tissue | Difference |
|---|---:|---:|---:|
| Fixed at 0.1 | 0.2373 | 0.2537 | +0.0164 [−0.0396, +0.0821] |
| Chosen separately inside training plates | 0.2373 | 0.2329 | −0.0045 |

The positive nearby coefficient in every fixed-penalty fold associated longer liver readings with earlier death conditional on the other terms. None of the fixed-penalty ranges for gains over clinical, tumor or individual assay channels excluded zero. The [event results](events.json) include equal weighting by plate and separate clinical, joint and ratio fits.

## Limits and replay

The three analyses reuse the same US outcomes. Published associations and marginal counts were known. Each local plan has a checksum without external timestamp. The follow-ups were informed by the earlier results. We resampled entire plates with replacement and kept copies together, using 2,000 refits for each pair analysis and 1,000 fixed-penalty refits for the event analysis. The second comparison also independently resampled lung participants. The percentile ranges condition on these studies and, for the Korean contrast, the published coefficient. Few batches, missing sample dates, nonrandom follow-up, unknown underlying liver disease and multiple analyses limit any interpretation. Adjacent liver is not necessarily healthy. These results cannot support individual decisions.

Use a private cache outside the checkout. Run from the project root in a clean Python 3.14 environment. In the standalone archive use the top-level replay.py instead.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 pyreadstat==1.3.9
python -m unittest tests.test_telo_liver
python studies/telomere/liver/replay.py ~/.cache/telobench-liver --download
```

Omit --download after caching the pinned public sources. The Korean table and text are pinned for inspection. The hazard ratio is transcribed. The [audit](audit.py) shares the data loader and independently forms unordered pairs, solves augmented least squares and verifies the main event estimates with a second optimizer. The full replay checks the three aggregate files and the script-free demo. No participant records are bundled. Source terms apply separately.
