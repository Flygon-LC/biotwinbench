# When a better division forecast produces a worse telomere estimate

[Offline demo](demo.html) · [Original local plan](PLAN.md) · [Results](results.json) · [Diagnostic calculations](cancellation.json)

**One of three checks passed.** The model predicted lower telomere measurements as cell populations divided. It improved on repeating the last reading in two external studies when given the later number of doublings. That check reuses the Korean samples. The 95% resampling ranges for the reduction in mean squared error include losses in both Korea (−7.0% to +65.9%) and the Czech Republic (−93.8% to +59.2%).

**Correction.** The original scorer accepted a tie against the model without the telomerase indicator after omitting the only positive cell line. The [plan](PLAN.md) required strictly positive gains after every omission. Removing that line makes the two models identical. The US test therefore fails by design. The only change to the original primary JSON (SHA-256 `5591e32bcb2b4ac4ea9a849508d1d0629410fec1797a791d540d687ed3b7314a`) is the US pass flag. No measured error or official rank changed. The earlier [diagnostic plan](CANCELLATION.md) records the initial verdict. These dated decisions are local, with no outside registration.

## What the forecast uses

The US training set has nine primary fibroblast lines and one HEK293 line. All US observations for a held-out line stay together. The primary score averages trajectories equally. The fitted loss was 0.01480 natural-log units per population doubling and the training 95th percentile was 60.0 doublings. The calendar forecast uses the first two observations and the later collection day, so it depends on when a measurement was available. [Lee et al.](https://doi.org/10.1371/journal.pone.0144177) describe passage at confluence. Timings may carry growth information. Only 32 of the 97 post-P3 growth observations had paired telomere results.

The Korean test failed in several ways. The model increased error by 15.9% compared with linear growth. It beat a calendar trend for only 8 of 14 donors, below the required 10. Its gain over that trend ranged from −150.9% to +79.2% in paired resampling, and removing one donor produced an 18.0% loss. The local model's error rose from 0.02958 to 0.03001 when given telomerase activity.

## Locked three-gate primary results

| Local criterion | Cohort & assay | Model MSE | Key comparators (MSE) | Relative MSE gain (95% bootstrap; min omit) | Verdict |
|---|---|---:|---|---|---|
| **Gate 1 · USA donor holdout** | Sturm 2022, 10 lines, 65 trajectories, 352 future qPCR `log(T/S)` points | **0.05627** (`hayflick_gated`) | `0.13943` (`repeat_average`) · `0.10585` (`calendar_drift`) · `0.10761` (`linear_gated`) · `0.09234` (`prospective_ridge`) | **+59.6%** [+36.0, +70.2; min +54.3] vs avg · **+46.8%** [+9.1, +74.2; min +28.2] vs cal · **+39.1%** [min +36.0] vs ridge | **Failed on tie** |
| **Gate 2 · South Korea zero-shot** | Lee 2015 (`PMC4669191`), 14 adult donors, 32 post-`P3` Southern-blot `log(kb)` points | **0.03064** (`hayflick_gated`) | `0.14721` (`repeat_average`) · `0.07981` (`repeat_last`) · `0.03662` (`sturm_calendar_drift`) · `0.02644` (`sturm_linear_division`) | **+79.2%** [+63.3, +89.3] vs avg · **+61.6%** [+20.8, +81.8] vs last · **−15.9%** [−100.9, +58.7] vs linear | **Failed** |
| **Gate 3 · Two-country division state** | Korea (`14` donors, `kb`) + Czech Republic (`PMC8035981`, `10` MSC lineages, `T/S`) | **0.05293** (KR) · **0.12958** (CZ) | KR: `0.07981` (`repeat_last`), `0.08465` (`passage_drift`) · CZ: `0.18823` (`repeat_p2`), `0.13829` (`passage_drift`) | KR: **+33.7%** [min Sturm omit +27.2%] · CZ: **+31.2%** [min Sturm omit +29.6%, min CZ omit +18.1%] | **Passed** |

## How the two errors interact

In [the post-scoring audit](CANCELLATION.md), each Korean prospective model sharing the two-visit anchor `y_0` decomposes exactly (`max_identity_gap = 1.7e-16`) around the true-division forecast `y_star`:

| Division model (`PMC4669191`, zero-shot) | Future `cPDL` MSE (`RMSE`, bias) | Donors won vs linear | Kinematics term `beta_US² * Div_MSE` | Rate-mismatch term `MSE(y_star)` | Bias-cancellation cross-term | End-to-end `log(TL)` MSE |
|---|---:|---:|---:|---:|---:|---:|
| `sturm_linear_division` (no ceiling) | 161.14 (`12.69 PDL`, `+8.73`) | — | 0.03528 | 0.05293 | **−0.06176** | **0.02644** |
| `hayflick_gated` (`D_max = 60.0 PDL`) | 42.10 (`6.49 PDL`, `+5.02`) | **14 / 14** | 0.00922 | 0.05293 | −0.03151 | 0.03064 |
| `age_hayflick_gated` (`45.7 PDL`) | 24.37 (`4.94 PDL`, `+3.91`) | **14 / 14** | 0.00533 | 0.05293 | −0.02336 | 0.03490 |
| `known_division_gated` (true `cPDL`) | **0.00** (`0.00 PDL`, `0.00`) | **14 / 14** | **0.00000** | 0.05293 | 0.00000 | 0.05293 |

The alternate 45.7-doubling ceiling has fitted age slope zero. It is a constant. The 21.73 average from the original audit describes the last paired observation. The mean of each donor's maximum across the full table is 23.88. Three Czech lines showed apparent lengthening.

## Stronger post-scoring checks

The separate TeloBench mitotic study rechecks these figures in `studies/telomere/mitotic/results.json` under `additional`.

* Multiplying early speed by 0.49729, learned on 57 dividing US trajectories, reduced Korean division error to 10.72 against 42.10 for the growth ceiling on the 32 paired readings. The slower straight line also won on all 97 follow-ups taken together (47.93 vs 84.78).
* Starting each prediction at P3 alone changes the ordering. Mean squared log errors become 0.01654 for the ceiling, 0.01802 for calendar drift, 0.01937 for unrestricted growth and 0.02997 with measured divisions. The inverse ordering in the table depends on the original two-reading starting estimate.
* Using the Czech sample's mean change in doublings produced error 0.11152, below 0.12958 with each line's own count. Averaging across every reassignment of counts gave 0.11305. The gain over persistence alone does not show a benefit from knowing the individual count.

Cell culture evidence cannot establish how people age, how to alter telomerase safely, or the effect of any treatment. No participant records are bundled.

## Reproduce

Open [demo.html](demo.html) directly offline. With Python 3.14 and NumPy 2.5.4 on Linux, run the commands below from the checkout or extracted kit root. The offline check verifies plan hashes, cross-archive identities and the rendered demo in under a second. The full source replay downloads 1.82 MB of pinned public tables into a private `0700` cache outside the repository, recomputes both archives across 20,000 paired donor-bootstrap draws, and runs 33 independent augmented least-squares checks.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/hayflick/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_hayflick
python -m studies.telomere.hayflick.replay
python -m studies.telomere.hayflick.replay "$HOME/.cache/telobench-hayflick" --download
```

## Attribution

- [Sturm et al., *Scientific Data* 2022](https://www.nature.com/articles/s41597-022-01852-y) supplied the [Cellular Lifespan Study table](https://doi.org/10.6084/m9.figshare.18441998.v2).
- [Lee et al., *PLOS ONE* 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4669191/) (`PMC4669191`) supplied `S1 Table` (`Days`, `cPDL`) and `S2 Table` (`TL (Kb)`, `TA (RTA)`).
- [Pilbauerova et al., *Biomolecules* 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8035981/) (`PMC8035981`) supplied Table 2 (`T/S`, `PD`, `PDT` across ten lines). Source publication licenses apply separately from the repository code license.
