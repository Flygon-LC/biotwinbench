# Whose signal helps?

[Interactive comparison](demo.html) · [Forecast model](../../../biotwinbench/simulators/telomere_visits.py) · [Independent calculation](audit.py)

**The strongest genomic forecast here was a person's average so far.** Adding a cell-free telomere signal to a fitted history model cut squared error by 2.1%, but only two of five people benefited. The linked forecast had 41.0% more squared error than the running average. In the reverse direction a promising gain survived removing any one person, yet other people's measurements worked even better on a common set of visits.

## One visit ahead

We used the [AMADEE-24 archive by Lazaryan et al.](https://doi.org/10.5281/zenodo.21859878) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is an Earth-based simulated mission. The people and their measurements were real. The data file contains six participants measured up to five times, before the mission and on days 3, 8, 11 and 15. Five people had consecutive visits. A missed visit breaks the pair. The two directions differ in eligibility because one cell-free reading is missing.

The target is the change in relative telomere signal between adjacent visits. We use the deposited HGF Cq minus TEL Cq for each DNA fraction, equivalent to the investigators' log₂ fold change up to a constant that drops out of differences. A cell-free measurement does not tell us how long the telomeres in a living cell are. These data span days. This test cannot establish long-term aging, telomerase activity, replication fidelity or cancer risk.

Each table entry is root mean squared error in log₂ units. **Lower is better.** We first average squared errors over a person's visits and then give each person the same weight. The percentage gains below compare squared errors before taking the square root.

| Forecast | Next genomic signal, 16 forecasts | Next cell-free signal, 15 forecasts |
|---|---:|---:|
| Repeat latest reading | 1.567 | 2.120 |
| Average all earlier and current readings | **1.319** | 1.880 |
| Fitted own history | 1.583 | 1.551 |
| Same fit plus external link | 1.567 | 1.514 |
| Tuned linear model, own history | 1.627 | 1.575 |
| Tuned linear model, both signals | 1.467 | 1.745 |
| Tuned linear model, own history plus other reference Cq | 1.435 | 1.628 |
| Tuned quadratic model, own history | 1.774 | 2.065 |
| Tuned quadratic model, both signals | 1.784 | 2.017 |

The linked update transfers the correlation 0.168531 from an [earlier GTEx analysis](../tissues/internal.json). It adds the other fraction's unexpected value after accounting for current level, baseline level, history mean and visit timing. We scale it by training residual variation and apply an [uncertainty correction](../tracking/PRECISION.md) developed in a different population. Repeated visits violate the simplest independent-noise interpretation of that correction. The model estimates a statistical association across channels.

In every fold one participant's entire series is excluded from training. Their earlier readings can update their own inputs. The other participants' complete histories calibrate the fits. This tests transfer to a person within the same mission. Real-time deployment on a new mission would require separate training data. The linear and quadratic fits choose their penalties separately by holding out whole people again inside training.

## What failed?

The [initial plan](PLAN.md) recorded before scoring required at least 5% error reduction, evidence from the separate joint fits, stability when dropping a person and specificity to the right person. **The linked model failed.** The primary 2.1% gain had a 95% resampling range of −1.6% to +26.0%. The linear joint fit improved on its own-history control by 18.7% [−3.6, +40.9]. Removing one person at a time and retraining changed that gain to between −29.8% and +92.3%. The quadratic addition lost 1.1%. On the 12 forecasts with a common three-step schedule, three of 24 assignments of the extra histories did at least as well as the correct assignment, including that assignment. [All initial results](results.json).

The reverse forecast added genomic signal to the cell-free model and gained 4.7% [−18.5, +16.5]. The corresponding tuned linear addition lost 22.7%. We did not select a direction based on the result.

## Does personal history explain the gain?

The [first follow-up](HISTORY.md) started with the running average. It used the other reading's deviation from that person's average through the current visit. At baseline the deviation is zero. For later forecasts the correction uses the external coefficient and scales learned from the training participants. The genomic forecast lost 4.1% [−9.4, +2.2]. The cell-free forecast gained 4.3% [−8.5, +11.3], including gains in all five deletion refits. Fitting the extra signal freely alongside own and reference deviations lost 3.2% on that outcome. [All history controls](history.json).

The [second follow-up](MATCH.md) tested whether the gain depended on having the correct person's extra reading. We restricted the comparison to four people with matching source schedules. For each forecast, the peers' mean uses the other eligible participants' deviations on that day. It requires other people's concurrent measurements and is a diagnostic of shared timing. We also reassigned the entire extra history all 24 ways, recalibrating each time.

| Target | Forecasts | Own extra history vs average | Peers’ mean vs average | Assignments as good as correct, including correct |
|---|---:|---:|---:|---:|
| Genomic | 8 | +3.7% | +2.9% | 10/24 |
| Cell-free | 10 | +5.4% | +11.6% | 17/24 |

[Matching results](match.json). A shared schedule, specimen handling or chance can all create apparent predictability. The study cannot distinguish among them. The smaller matched sets differ from the original test and the later analyses were chosen after scoring.

The ranges use all 3,125 ordered resamples of five people with replacement, with original held-out predictions fixed. They describe sensitivity to weighting five people. They do not capture training uncertainty, a new mission or the number of comparisons tried. Each deletion test retrains every prediction. There is no external preregistration. No ranking has changed.

## Replay

Keep input files local and outside version control. From an extracted TeloBench replay package with NumPy installed, run `python replay.py --mission-only --download`. From the repository or bundle the following steps work individually.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
data="$(mktemp -d)"
python -m unittest tests.test_telo_visits
python -m studies.telomere.mission.evaluate "$data" --download --check
python -m studies.telomere.mission.history "$data" --check
python -m studies.telomere.mission.match "$data" --check
python -m studies.telomere.mission.audit "$data" --check
python -m studies.telomere.mission.demo --check
```

The loader requests only the compressed bytes of `data/cfRTL.csv` in the [pinned revision archive](https://zenodo.org/records/21859878), checks the extracted file digest and saves it as `mission-cfRTL.csv`. For offline use put that file in the data directory and omit the download flag. The independent calculation reconstructs the visit pairs directly from that CSV and solves the ridge normal equations separately. It checks twelve reported errors across the two directions. The primary scripts verify all other results. The bundle contains only code, study notes and aggregate outputs for this study.
