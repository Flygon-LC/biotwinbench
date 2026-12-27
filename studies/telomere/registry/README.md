# One missing count can flip the result

[Interactive demonstration](demo.html) · [Original plan](PLAN.md) · [Input counts](counts.json) · [Results](results.json) · [Independent calculation](verify.py)

**Across two groups with lung disease, a blood telomere category predicted recorded events better than the diagnosis category. Whether it adds information once we know the diagnosis remains unresolved.** We proved the first comparison for every table compatible with three sets of published counts. We found explicit examples giving opposite answers to the second question. The primary test failed. A [separate scan comparison](#can-lung-scans-account-for-the-difference) shows exactly where a result from one scan finding can break down with two.

This is retrospective research on aggregate data. It adds a two-state observation model and an audit of missing joint measurements to TeloBench. We used no personal records. No change to the whole-body model's default dynamics, any competition result or a clinical decision. The exercise cannot establish an individual’s true risk, a mechanism of aging, a treatment effect or the safety of changing telomerase.

## Check the source before interpreting the result

[Zhang et al., European Respiratory Journal](https://doi.org/10.1183/13993003.00441-2023) analyzed two-year transplant-free survival. We use the printed numbers of people and events in [Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10695771/#F2) and [Figure 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10695771/#F3) and unweighted diagnosis totals in Tables 1 and 2. In our analysis, an event is one counted by the investigators. A person with no recorded event may have had incomplete follow-up. Censoring, treatment changes and competing risks cannot be recovered from these counts. No hazard ratio enters the predictions.

The discovery group had DNA measured at UTSW/CUMC and the replication group at UCSF. Some recruiting centers contributed to both groups. According to page 2 of the [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC10695771.1/ERJ-00441-2023.Supplement.pdf), 40 patients measured at both sites were assigned to replication only. This tests transfer between disjoint groups within one investigation. The reverse comparison reuses the groups. We knew all the reported counts and the investigators’ findings before writing the local plan. The plan digests guard against unnoticed edits. They do not certify blinding or preregistration.

We used fibrotic hypersensitivity pneumonitis (fHP) and unclassifiable interstitial lung disease (uILD). Both appear in the two figures. Blood leukocyte telomere length (LTL) was measured by qPCR. “Short” means below the age-adjusted 10th percentile of normal. The following sums combine exposure groups. The first number is the event count.

| Group | Short | Other | All |
|---|---:|---:|---:|
| Discovery | 31/88 | 46/292 | 77/380 |
| Replication | 27/80 | 33/209 | 60/289 |
| Both, fHP | 23/69 | 28/213 | 51/282 |
| Both, uILD | 35/99 | 51/288 | 86/387 |

**Source discrepancy.** Across all three diagnoses Tables 1 and 2 imply 57 + 65 + 21 + 63 = 206 short readings among 938 people. The Results text and Figure E6 show 28%, 33% and 12% for fHP, uILD and connective tissue disease-associated ILD, respectively. Applied to the unweighted denominators 282, 387 and 269, even allowing rounding to the nearest percentage point, these would imply 235 to 242. The counts in Figures 2 and 3 agree with each other. They imply 69 short readings for fHP and 99 for uILD, leaving 38 in the third diagnosis if all denominators coincide. A different denominator or definition could matter. We cannot reconcile all readings as unweighted counts of the same groups. We exclude the third diagnosis from scoring, keep the count-based interpretation explicit, and test which findings depend on it below.

## What can be reproduced without patient data?

For each of two later exposure groups separately, the public counts give lab by marker totals with events, diagnosis by marker totals with events, and lab by diagnosis sizes. The JSON arrays use this order.

* First axis is exposure, recorded then unrecorded. Lab order is discovery then replication. Diagnosis order is fHP then uILD. Marker order is short then other. Count pairs are [people, events].
* The two exposure groups refer to initiation during follow-up. We sum over this variable before any primary fit. Future exposure never enters a primary forecast.
* Within each exposure group choose the size of the discovery fHP short group, then its event count and the event count among the remaining discovery fHP group. All other entries follow by subtraction. Reject any cell with fewer people than events or any negative count.
* The two sets of 891 and 3,472 possibilities give 3,093,552 joint tables. Adding over exposure leaves 14,760 distinct tables. The results are sharp bounds relative to these selected margins only. No table has an assigned probability. Further information could narrow the set.

We calculate mean squared probability error (Brier score) using group counts. For size n and event count e, a prediction p incurs total loss e(1−p)² + (n−e)p². This exactly equals adding binary errors row by row. Fit each group's probability as (e + 0.5)/(n + 1) on the other cohort. We independently fit one probability, two by diagnosis, two by LTL, or four by diagnosis and LTL. Lower scores are better.

| Held-out group | Constant | LTL | Diagnosis, all possible | Both, all possible |
|---|---:|---:|---:|---:|
| Replication | .16453 | .15813 | .16392–.21344 | .15756–.27186 |
| Discovery | .16161 | .15486 | .16113–.23132 | .15437–.29799 |

The LTL-only rule improved on the refitted diagnosis rule by at least **3.53%** and **3.88%** (bounds rounded down). The corresponding minimum log-loss gains were 3.22% and 3.50%. But against the training constant the 95% resampling ranges were −2.83% to +9.24% and −0.76% to +8.59%. We resampled each lab's four observed marker-by-event counts with independent multinomial draws and refitted both models 20,000 times. These ranges omit clustering, differential follow-up and changes of assay. Guarantees about observed counts do not imply certainty in a new cohort.

A stronger comparison, adding LTL to diagnosis, allowed a **65.71% loss to a 9.38% gain** on replication and a **71.80% loss to an 8.62% gain** in reverse. These are paired extrema over compatible tables. They are not ratios of independently chosen endpoints in the table above. Permuting the short label within diagnosis, the one-sided probability of at least the recorded number of events in the short group ranged from 0.00000095 to 0.831 on replication and 0.000000052 to 0.038 in reverse. This exact hypergeometric calculation assumes exchangeability within the specified groups. Unmeasured differences can break that assumption. No adjustment for multiple analyses.

**Sensitivity.** In replication, five discordant label exchanges or 21 extra recorded events among those above the cutoff erase the LTL gain over the training constant. The corresponding reverse counts are eight and 27. These are adversarial tipping points under a fixed forecast. Available counts cannot establish that these changes happened or that enough censored observations exist to allow them.

## What if some reported margins are unreliable?

[Order check](MARGINS.md). Discard the diagnosis-specific numbers of short readings. Retain only the lab-by-marker table, lab-by-diagnosis sizes and the total of 51 fHP events. Allow a diagnosis-only model to see even the test outcomes and set any two probabilities so long as it preserves the order of raw training event proportions. If the order reverses or training rates tie, the optimal ordered forecast is the test grand mean. Otherwise it is the two test proportions.

There are 52 ways to split 51 fHP events across the labs. Even this rival's lowest Brier errors are .16266 and .16032. The transferred LTL rule has **at least 2.79% and 3.40% lower error**. This result holds in both directions for any pooled fHP total from 46 through 69, with log loss agreeing for 47 through 69. With no restriction on the total the result can reverse. Letting the rival reverse its ranking also breaks the guarantee. This is a narrow bound on two-category rules. It cannot cover continuous age, imaging or lung function.

One additional aggregate could settle the replication label-exchange check. Across the original compatible tables, if the replication group had at least 16 of the 51 fHP events, every remaining conditional tail would be below .05. If it had fewer, both answers would still be possible. This would not settle added predictive accuracy.

## What changes in the demo?

The examples are chosen to illustrate uncertainty. Within each lab they preserve every pairwise table of diagnosis, marker and event after summing over exposure. They also admit completions matching all three original sets of margins. We selected the largest joint-model score swing with at least three choices, five events and five non-events per cell, and an event proportion at least as high for short LTL within each diagnosis and lab.

In these hypothetical tables, fHP accounts for 21 test events. Moving one event to the short fHP cell requires a compensating change in the other three test cells and the opposite changes in training. There are seven choices shown in the score archive. Going from 14 to 13 flips the sign. With eight, the short and remaining test groups for fHP have identical event rates (8/48 and 13/78), even though the training difference is large. No claim that any example is the patients’ actual table.

## Other checks and failures

* [Shared effect](SHARED.md). Replacing four rates with an additive linear probability model with one common marker slope across diagnoses still allowed a 7.89% loss on replication. We clipped predictions for transferred probability scores. The separate diagnostic centering on test means uses unrestricted squared loss. Pooled conditional label-exchange tails could reach .229 even after stratifying by lab and diagnosis. Adding exposure strata did not resolve the uncertainty.
* [Shape restriction](SHAPE.md). Even the 5,864 collapsed tables meeting the demo's minimum counts and direction rule allow the four-rate model to lose 30.53% in replication and 23.38% in reverse. Averaging the trained diagnosis estimate with the unsmoothed LTL estimate improved on diagnosis alone by at least 2.76% and 2.79%. This fallback was selected after seeing the results. Squared loss favors averaging when the simpler marker forecast already wins. No evidence of an interaction follows.
* **Different endpoints.** [Newton et al., Tables 1 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6680304/) report a broader IPF composite including hospitalization and lung-function decline in addition to death and transplantation. We summed over the interim PANTHER groups and the eligible ACE placebo subgroups. LTL frequencies in the JSON are ordered the same way within each arm or exposure stratum. Compared to the discovery training constant, its two LTL forecasts reduced Brier error by 10.42% in PANTHER (28 events in 79) and 1.64% in ACE (15 in 50). In ACE they lost to the best constant fitted to ACE itself. An IPF gap transferred back to the registries did not consistently improve over diagnosis. These checks mix follow-up windows and case definitions and cannot confirm the main endpoint.
* **Exposure check.** Raw differences of differences in event fractions were .184 and .201. A separate four-probability fit slightly improved on an additive fit, but lost to the marker-only fit on replication. The authors used weighted Cox models with time-dependent exposure. Neither their hazard ratios nor our raw counts identify a treatment recommendation here.

## Can lung scans account for the difference?

This [exploratory matched comparison](SCANS.md) asks a different question. Pool both laboratories. Pick two people with the same diagnosis and the same finding on a scan. A model using only those categories must predict the same event probability for both people, even after refitting. Can the marker help predict the **difference** between their two recorded outcomes? The score ignores errors in the average for each group. It is possible to do well here and badly at forecasting individual outcomes.

### An outside estimate

Use the shared within-trial probability gap from [Newton et al., Tables 1 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6680304/). In PANTHER the counts were 21/49 versus 7/30. In ACE they were 9/28 versus 6/22. Weight each gap by the product of its two group sizes divided by their sum. This gives **0.136865**. For two people in the registry predict zero difference if their marker groups agree and otherwise predict a 0.136865 higher recorded event fraction for the short group. This uses no registry outcomes in the numerical fit. We had already inspected the registry results, tried this slope in another model and seen the trial counts before designing the comparison. Disease definitions and endpoints differ. We cannot verify participant overlap from aggregate data.

### Which way to read the scan table

[Zhang supplement, Table E1, page 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC10695771.1/ERJ-00441-2023.Supplement.pdf) gives counts for a radiographic usual interstitial pneumonia pattern (UIP) and honeycombing. The headings are ambiguous. For example, in fHP the UIP pair is 12 (17%) and 16 (8%). The counts sum to 28, the UIP total. The percentages agree with 12/69 and 16/213. We read the two columns as positive findings among the short and remaining groups. For honeycombing they give 30 and 40. For uILD the UIP pair is 22 and 55, and the honeycombing pair 35 and 85. This reading is an assumption.

Checking both percentages for each finding against every possible integer denominator, allowing rounding including ties, gives 69–70 short in fHP, 99–101 in uILD and exactly 38 in CTD-ILD. Given the 206 from the main tables, only 69 + 99 + 38 works. These agree with the figures. This cross-check cannot establish what the authors intended or explain Figure E6. The [transcription](scans.json) records each total, the two scan-positive totals, then each count and printed percent in order.

### What survives matching

All rows include diagnosis. Each single finding is a separate binary match. Relative reductions use the tied prediction as reference. Ranges cover every allocation consistent with the pooled diagnosis, marker, event and single-finding counts above. Neither imaging by event nor the two findings jointly are given. We sum over sites and later exposure. This pooling can hide different associations by lab.

| Additional match | Allocations | Squared difference error reduction | Largest one-sided conditional tail |
|---|---:|---:|---:|
| UIP | 264,316 | 3.155% to 6.693% | 0.00000869 |
| Honeycombing | 1,302,912 | 1.638% to 6.575% | 0.000828 |
| Both | Unknown overlap | A loss is possible | Not tested |

Within a matched group of n people, weight each unordered pair by 1/n. Let s be the short count, e the event count, k events in the short group and b the trial gap. Pairwise squared loss for a tied prediction sums to e(n−e)/n. Subtracting the new loss gives 2b(k−se/n) − b²s(n−s)/n. Sum across groups before dividing. The [observation model](../../../biotwinbench/simulators/telomere_registry.py) uses this identity. Pair counts never serve as independent sample sizes. Conditional tails count 58 or more events among the short group under uniform label exchange within groups, treating each person once. They assume exchangeability, are exploratory and have no multiplicity adjustment. They do not test the size of the gain.

These bounds describe missing counts in a **fixed sample**, with a fixed outside gap. They are not confidence intervals. All positive gaps below 0.26878 for UIP or 0.18068 for honeycombing still help across the corresponding allocations. As a later sensitivity check, 20,000 independent binomial resamples at fixed trial group sizes, seed 4502, gave a central 95% range of **−0.0267 to +0.2966** for the gap. Uncertainty in the outside estimate alone reaches beyond both useful ranges. This does not account for population shift or sampling the registry again.

### Why two findings change the answer

Both scan flags together make four categories per diagnosis. We tried every overlap allowed by the two counts in each marker group. To minimize the reduction at fixed overlap, put as many events as possible in groups with the largest s/n, separately for short and remaining people. This maximizes the only varying term, the sum of se/n. A reversal remains possible even when each of the eight categories has at least five people from each marker group, using the pooled margins.

[Additional sensitivity check](LIMIT.md). For these particular counts and the fixed gap, **every allocation helps if each nonempty diagnosis and scan category has an event fraction strictly below 40%. At 40% a loss is possible.** This is a mathematical condition on an unreported table. It has no standing as a clinical cutoff. The actual fractions are unknown. For a strict limit the maximum allowed count is floor((2n−1)/5). Relax the quota of short events only when maximizing the sum of se/n, retaining the observed 58 in the formula. Even this conservative calculation leaves a reduction of at least 0.00005682 per person. With equality allowed, a possible allocation gives −0.00004477. The signs are more informative than these tiny differences.

[One invented allocation](possible.json) verifies that the reversal at 40% works even with the original exposure and lab margins and unweighted imaging totals. Its axes are exposure, laboratory, diagnosis, scan category (both, UIP alone, honeycombing alone, neither), marker and event status (event, other). CTD sizes omit the diagnosis and event axes. An integer feasibility solver supplied this example. The replay checks it by addition and needs no solver. It represents no actual records. [A separate proof](scan_proof.py) checks the strict bound by capping each category’s contribution at several rational multipliers, verifies the reversal by counting discordant pairs, and independently calculates the single-feature extrema and exact tails.

What would settle this? For each nonempty diagnosis and joint scan group, the size, short count and total event count suffice for the pooled pair score when the overall short event count is known. The same totals by laboratory would permit a separate check in each. Individual prognosis would require richer baseline controls and follow-up information. No individual data are requested here.

## Check a separate cohort locally

The [offline scorer](score_groups.py) uses only Python's standard library. Try it on the invented reversal from the archive.

```sh
python -m studies.telomere.registry.score_groups --example > example.json
python -m studies.telomere.registry.score_groups --input example.json
```

The expected relative reduction is −0.03255%. Running the same example with different group definitions changes the question.

For a new research check, fix the cohort, endpoint, observation period, assay cutoff and matching variables before seeing the scores. Use only approved aggregate data on the authorized system. Keep inputs local and never include identifiers. Supply one JSON object with two fields. In `groups` list one triple [number of people, number short, number with a recorded event] per nonempty stratum. Every person must be counted exactly once. In `events_in_short` supply a single integer for the number of people who were short and had an event in the entire cohort. The program can reject inconsistent counts. It cannot check duplicate people, follow-up, comparability or sampling uncertainty. The fixed gap is the one above. A positive score means lower matched-pair error in the supplied sample only.

## Reproduce

Use a clean Python 3.14 environment from the checkout or extracted archive root. The independent verifier requires only the standard library.

```sh
python -m studies.telomere.registry.verify
python -m pip install -r studies/telomere/registry/requirements.txt
python -m unittest tests.test_telo_registry
OPENBLAS_NUM_THREADS=1 python -m studies.telomere.registry.replay
```

Optional online check with `python -m studies.telomere.registry.sources ~/.cache/telobench-registry`. It checks the primary tables, Newton composite counts and the SHA-256 hashes of the two figure images and supplement. Compare the figures and supplemental Table E1 manually with the input JSON. The program does not OCR the images. The full replay and offline demo need no source download once dependencies are installed.

The verifier independently enumerates the two event-status tables for each marker level, forms every sum directly, checks both extreme joint gains in replication, recomputes the replication label-exchange endpoints with integer combinatorics, and verifies the Brier order certificate using fractions. It shares the transcribed data. It cannot resolve ambiguity in the publications.
