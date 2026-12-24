# BioTwinBench · Exercise recovery

[Interactive scores and practice](https://labs.flygonlc.com/aging/bench#exercise) · [Plan](PLAN.md) · [Budget check](BUDGET.md) · [One prompt](prompt.txt) · [All calls](sealed.json) · [Results](board.json)

**The other signals helped most when a reading went missing.** Two US survey cycles contributed 2,227 adults aged 18–49. Adding the other two signals to a regression reduced mean squared error by **4.25%** and **3.60%** when the target signal stopped after warm-up. The corresponding gains with a complete history were 0.49% and 0.45%. Only the missing-signal condition met our advance criterion of a positive lower interval endpoint in both cycles.

This experiment tests short-term recovery after exercise. It contributes no points to the earlier ten-test Overall. Forecast selection, statistical dependence between signals, and a causal mechanism of human aging are different questions. This study addresses the first two.

## What was held out

All computations on people ran locally. We used CDC/NCHS public NHANES treadmill examinations, linked within a survey cycle to demographics using the study's sequence number. Each model saw six lines of aggregate validation errors and correlations from the development sample. Each response chose weights for four trained forecasts of pulse, systolic pressure and diastolic pressure. We forecast the first two recovery minutes from measurements through exercise stage 2. The two conditions and two time points use the same people.

| Public cycle and codebook | Adults in CVX | Passed timing screen | Complete | Role |
|---|---:|---:|---:|---|
| [1999–2000](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/CVX.htm) | 2,820 | 1,357 | 972 | Development only |
| [2001–02](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/CVX_B.htm) | 3,299 | 1,569 | 1,117 | First temporal test |
| [2003–04](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/CVX_C.htm) | 2,976 | 1,514 | 1,110 | Second temporal test |

Git records the [plan, models and development fits](https://github.com/Flygon-LC/biotwinbench/commit/2a225cf), [analysis code](https://github.com/Flygon-LC/biotwinbench/commit/d395298), [sealed responses](https://github.com/Flygon-LC/biotwinbench/commit/77efa34) and [additional budget screen](https://github.com/Flygon-LC/biotwinbench/commit/d6ac404) in that order. We downloaded the two held-out exercise files for this run after pushing those commits. The order is auditable. The access timing is the operator's account. The source studies are public, may be familiar to pretrained models, and use the same survey program. This is retrospective temporal validation. We have no privately witnessed or prospective participant outcomes.

## What the repeated runs show

All 36 model IDs received five new calls apiece with the same message, maximum token request and socket timeout. No retry, tool or score feedback. The API returned 97 valid numerical responses, 72 output-limit stops, six invalid formats and five HTTP 400 errors. We verified 175 generation receipts. Total reported cost was $1.80. Billing details and secrets stay local. Provider-specific reasoning options, tokenizers, hardware, and sampling vary. Low variance can also reflect near-identical answers.

**Requested reasoning effort.** The [frozen roster](roster.json) and [collector](collect.py) specify the same request for each model across its five calls. We requested `low` for 32 models and `none` for Tencent Hy4 and Mistral Large 4. We omitted the field for Command A and Llama 4 Maverick (shown as Default). The website exports these settings as `requested_effort`, with JSON `null` for Default. We cannot verify how much reasoning a provider performed. Reasoning can use part of the 2,048-token allowance. This study measures performance under a common requested output limit.

**15 models** completed all five calls within the reported token budget. Nine beat the development-optimized blend on average and eight did so in both cycles. The initially specified rule based on five valid responses admits a sixteenth model, Grok 4.7. Its recorded completion counts exceed the requested cap on every call. Including it, ten beat the blend on average and nine did so in both cycles. The downloadable board preserves those original ranks. The website defaults to the stricter screen and allows switching. Partial submissions stay unranked.

Each score averages 24 cells, then five trials. In each cell, 50 means the model tied a ridge regression using the target history, workload, age and sex. Higher is better. These are relative error points, not percent accuracy. Each row of the six-by-four answer is normalized and reused across both minutes and both test cycles.

| Within budget | Model | Mean / 100 | Gap vs fitted blend | Paired 95% interval | Distinct answers |
|---:|---|---:|---:|---:|---:|
| 1 | Claude Sonnet 5.6 | 50.6598 | +0.0395 | [+0.0173, +0.0618] | 5 |
| 2 | Claude Fable 5.2 | 50.6565 | +0.0361 | [+0.0151, +0.0574] | 5 |
| 3 | Gemini 3.8 Flash | 50.6428 | +0.0225 | [+0.0033, +0.0424] | 5 |
| 4 | GPT-6.3 Astra | 50.6423 | +0.0219 | [+0.0144, +0.0289] | 5 |
| 5 | GPT-6.2 Sol | 50.6393 | +0.0190 | [+0.0083, +0.0322] | 5 |
| 6 | Seed 2.1 Turbo | 50.6393 | +0.0190 | [-0.0067, +0.0451] | 5 |
| 7 | GPT 5.5 | 50.6358 | +0.0154 | [-0.0095, +0.0415] | 5 |
| 8 | Gemini 4 Argon | 50.6319 | +0.0116 | [-0.0112, +0.0328] | 5 |
| 9 | Claude Opus 5.6 | 50.6254 | +0.0050 | [-0.0048, +0.0148] | 5 |
| 10 | Command A | 50.5986 | -0.0218 | [-0.0635, +0.0150] | 2 |
| 11 | Llama 4 Maverick 17B Instruct | 50.5888 | -0.0315 | [-0.0709, +0.0052] | 4 |
| 12 | Claude Haiku 5.5 | 50.5761 | -0.0443 | [-0.1197, +0.0133] | 5 |
| 13 | Tencent Hy4 | 50.5419 | -0.0784 | [-0.1457, -0.0155] | 5 |
| 14 | GPT-6 Luna | 50.5389 | -0.0814 | [-0.1358, -0.0271] | 5 |
| 15 | Beam 1.0 | 50.5054 | -0.1149 | [-0.2148, -0.0137] | 5 |

Individual runs were led by Claude Fable 5.2, Claude Sonnet 5.6, Claude Sonnet 5.6, Claude Sonnet 5.6 and Gemini 4 Argon. The leading means differ by **0.0034 points**. An exploratory paired comparison after selecting those two gave a 95% interval of **−0.0063 to +0.0145**. The ordering is unresolved. Intervals use 4,000 resamples of whole sampling units within survey strata, paired across methods, with five independently resampled calls per entrant. They condition on development fits and do not correct for model selection, multiple comparisons or unobserved sampling effects.

| Comparison | Mean / 100 |
|---|---:|
| Last available reading | 29.440 |
| Own-history ridge | 50.000 |
| Joint ridge | 50.562 |
| Own-history boosted trees | 49.076 |
| Joint boosted trees | 49.501 |
| Joint two-step change model | 49.745 |
| Equal weights | 50.621 |
| Development-optimized weights | 50.620 |

Simple equal weights essentially matched optimization. The two-step model on its own fell below the reference. No score measures how much of a human has been simulated.

## Signal checks

Percent reduction in squared error from adding the other signals to an otherwise matched fit. Average the six target-minute ratios within each condition and cycle, giving every measurement equal weight. Brackets show paired 95% intervals. The matched trees are a secondary check.

| Method and history | 2001–02 | 2003–04 |
|---|---:|---:|
| Ridge, full | 0.49 [0.23, 0.79] | 0.45 [−0.01, 0.90] |
| Ridge, missing | 4.25 [3.33, 5.20] | 3.60 [2.86, 4.40] |
| Trees, full | 0.23 [−0.53, 1.00] | 0.66 [−0.09, 1.35] |
| Trees, missing | 3.16 [2.20, 4.14] | 2.59 [1.67, 3.60] |

For example, when exercise systolic pressure was missing, minute-two root mean squared error fell from 16.43 to 15.80 mm Hg and from 16.86 to 16.26 mm Hg. The [raw-unit errors](holdout.json) are indexed by cycle, full then missing, HR then systolic then diastolic, minute 1 then 2, and method in the order listed in [physiology.py](physiology.py). Each corresponding six-by-six matrix contains mean error cross-products, including bias.

**Exploratory check after scoring.** Two blood-pressure readings can come from the same cuff. We also removed both exercise pressures together and gave every model all three warm-up readings. With no exercise pressure input, adding exercise heart rate reduced systolic MSE by 1.87% and 2.09%. The diastolic intervals both crossed zero. In the reverse direction, exercise pressures reduced heart-rate MSE by 2.99% and 2.18%. These are small effects. For example, the latter reduced minute-two heart-rate RMSE from 11.95 to 11.84 beats/minute. See [sensor check](sensor.json) and [code](sensor_check.py).

This was simulated signal loss among complete cases. People who cannot finish treadmill testing may differ. Protocol selection and workloads can contain information about physiology. The equal-person analysis is not a national estimate. Results cannot establish a treatment effect, causal organ link, clinical usefulness, or aging trajectory. A stronger next test would lock these fits and test genuine sensor outages or a different exercise protocol at an independent site.

## Replay without spending money

From this folder, with Python 3.11 or newer, the first two commands need only the standard library, the repository and no network. The second checks stored digests and recomputes ranks and points from aggregate moments. Recomputing sampling intervals requires the original public files.

```sh
python3 replay.py
python3 replay.py --check
```

For the full local rebuild, use a fresh Python 3.14 environment. Observe the [NCHS public data conditions](https://www.cdc.gov/nchs/policy/data-user-agreement.html). Keep downloaded records private and outside the repository. The scripts read or download CVX and DEMO in each cycle, then check source hashes, development predictions, held-out errors and intervals. The audit calculates the loss directly on each person's predicted value for all 80 complete entries, independent of the quadratic-form score calculation. It uses the same base forecasts.

```sh
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
DATA="$(mktemp -d)"
python3 setup_round.py "$DATA"
python3 analyze.py "$DATA"
python3 sensor_check.py "$DATA"
python3 audit.py "$DATA"
python3 checks.py
python3 export_site.py "$DATA/exercise.json"
```

The [submission collector](collect.py) makes paid requests and is unnecessary for replay. Only numerical weights and request metadata are archived, with hashes in place of private generation IDs. The website's practice view recomputes scores locally from the first four rows and columns of each cross-product matrix. Anyone can see outcomes now. Practice entries cannot enter this locked round.
