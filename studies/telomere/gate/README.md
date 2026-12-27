# What counts cell divisions — and where an epigenetic telomere proxy reverses

[Open the offline demo](demo.html) · [Primary plan](PLAN.md) · [Primary results](results.json) · [Hayflick deceleration and three-lab audit](deceleration.json)

Does telomere attrition count mitotic cell divisions or elapsed calendar time, and does telomerase (`TERT`) gate that loss across independent laboratories? **Our locked primary test on the 140-CpG `DNAmTL` clock failed across all three studies (`passes = false`).** Investigating that failure across 595 longitudinal and paired profiles from three laboratories uncovered two sharp results:

1. **The 140-CpG `DNAmTL` clock decoupled from and reversed replicative attrition on EPIC arrays.** In `GSE268145` (64 serial trajectory stages of human `BJ-CRL-2522` fibroblasts), 140-CpG `DNAmTL` *rose* by **+0.0156 and +0.0151 kb per population doubling** as primary telomerase-negative cells divided toward senescence (+0.33 and +0.56 kb total), ranking the true `hTERT` telomerase gate **6th of 6** possible assignments. In `GSE227160` (48 profiles across 6 human donors in skin fibroblasts, bone-marrow MSCs and adipose MSCs, with all 140/140 CpGs present), `DNAmTL` dropped less at replicative exhaustion (**−0.044 kb**) than at middle passage (**−0.183 kb**) or acute zero-division doxorubicin senescence (**−0.094 kb**). In Sturm et al. (`Figshare 18441998`), 16 of 57 dividing primary trajectories had positive `DNAmTL` slopes despite losing physical telomeric DNA.
2. **Physical qPCR `log(T/S)` and principal-component `PCDNAmTL` tracked Hayflick-decelerated, telomerase-gated divisions.** In a [post-scoring follow-up](DECELERATION.md) on the same 65 Sturm trajectories (351 future forecasts across 10 held-out cell lines), projecting future divisions strictly from two early visits and target calendar day with a training-estimated proliferative ceiling (`hayflick_gated`, using no future passage or division counts) reduced held-out trajectory mean squared error on physical `log(T/S)` by **60.5%** against the prefix average, **47.9%** against calendar-time drift, and **40.3%** against a 7-feature inner-CV ridge model—staying positive under all 10 single-line omissions. On `PCDNAmTL`, the 1-parameter gated division counter beat 6-feature step-informed ridge by **34.5%** (`95%` donor bootstrap **+6.8% to +74.5%**).

These cultured-cell analyses are retrospective, and the Hayflick follow-up was designed after scoring the primary `DNAmTL` failure. No participant or donor rows are bundled, official BioTwinBench rankings remain unchanged, and the results support no clinical aging, cancer-risk or telomerase-intervention claims.

## Locked primary results on 140-CpG `DNAmTL`

Each trajectory starts with a two-observation prefix. `gated_division` learns a single per-division attrition rate (`beta_div = −0.00221 kb/doubling` across Sturm `TERT−` trajectories) and sets replicative loss to zero for telomerase-positive lines (`HEK293` and `BJ-hTERT`) and contact-inhibited cultures.

| Locked primary test (140-CpG `DNAmTL`) | Cohorts & scope | Gated division MSE | Key comparator MSE | Relative gain (95% bootstrap) | Verdict |
|---|---|---:|---:|---:|---|
| **Test 1 · Sturm donor holdout** | 10 lines, 65 series, 351 forecasts | 0.06984 | 0.05509 (`repeat_average`) · 0.05127 (`ridge`) | −26.8% [−260.8, +30.7] | Failed |
| **Test 2 · GSE268145 zero-shot** | 4 `BJ` trajectories (`Primary` vs `hTERT`), 43 future stages | 0.09864 | 0.08014 (`repeat_average`) · 0.10083 (`ungated`) | −23.1% [−165.7, 0.0] · gate rank 6/6 | Failed |
| **Test 3 · GSE227160 zero-shot** | 6 donors, 3 cell types, 24 non-baseline states | 0.03118 | 0.03406 (`repeat_young`) · 0.02768 (`generic_senescence`) | −12.7% vs generic senescence [−65.9, +57.0] | Failed |

In `GSE268145` (101 of 140 probes present, 83.16% absolute weight share), unscaled transfer (`c = 1.0`) also lost (−28.2% vs prefix average), and extrapolating to deep senescence (`PDL 104`, observed `DNAmTL` 6.91 kb vs ~6.45 kb early) doubled squared error relative to persistence. In `GSE227160` (all 140 probes present), within-donor condition permutation gave a tail fraction of **0.688** because `RS` rebounded above `Middle_passaged` in 4 of 6 donors while acute zero-division senescence (`IRR-SIPS` / `Dox-SIPS`) fell below `RS` in 3 of 6 donors.

## Post-scoring diagnostics: Hayflick deceleration and assay contrast

Two structural factors separated physical `log(T/S)` and `PCDNAmTL` from 140-CpG `DNAmTL` in [the follow-up audit](DECELERATION.md):

* **Directionality across 57 dividing `TERT−` trajectories in Sturm.** Within-trajectory OLS slopes against cumulative doublings were negative in **57 of 57** trajectories for `PCDNAmTL` (median `−0.00983 kb/PDL`) and **56 of 57** for physical `log(T/S)` (median `−0.01596 / PDL`), versus **41 of 57** for 140-CpG `DNAmTL` (median `−0.00431 kb/PDL`). Meanwhile, across 298.8 days and **271.1 doublings** in telomerase-positive `HEK293`, physical `log(T/S)` did not shorten (`+1.111`) and `PCDNAmTL` drifted by only `−0.0007 kb/PDL`, whereas ungated division projections blew up (`MSE 9.402` vs `0.456` gated on `log(T/S)`).
* **Removing future-passage leakage and adding a proliferative ceiling.** In `PLAN.md`, `passage_drift` and `statistical_ridge` received future `Passage_k − Passage_2` (which stops incrementing as confluent splits slow), while `gated_division` extrapolated early division velocity linearly across calendar days. Replacing linear velocity with a training-only 95th-percentile proliferative ceiling (`54.3–60.7 PDL` across folds) and comparing strictly calendar-prospective models at visit 2 produced consistent gains on both physical `log(T/S)` and `PCDNAmTL`:

| Sturm donor-holdout diagnostic (351 forecasts) | Physical `log(T/S)` traj MSE | Gain of `hayflick_gated` (95% CI; min omit) | `PCDNAmTL` traj MSE | Gain of `hayflick_gated` (95% CI; min omit) |
|---|---:|---:|---:|---:|
| **`hayflick_gated` (2 physical params)** | **0.05516** | — | **0.00438** | — |
| `hayflick_ungated` (no `TERT` gate) | 0.06990 | +21.1% [0.0, +45.7]; min 0.0% | 0.00521 | +16.0% [0.0, +38.3]; min 0.0% |
| `prospective_ridge` (7 features, inner CV) | 0.09245 | **+40.3%** [−4.1, +73.1]; min **+37.7%** | 0.00898 | **+51.2%** [−7.2, +75.3]; min **+20.6%** |
| `calendar_drift` (elapsed days) | 0.10580 | **+47.9%** [+12.8, +74.0]; min **+30.0%** | 0.01245 | **+64.8%** [+28.5, +79.7]; min **+57.6%** |
| `linear_gated` (no Hayflick ceiling) | 0.11059 | **+50.1%** [+29.6, +81.2]; min **+45.3%** | 0.02289 | **+80.9%** [+57.6, +89.6]; min **+74.3%** |
| `repeat_last` (`L_2`) | 0.12644 | **+56.4%** [+27.5, +69.7]; min **+50.4%** | 0.02807 | **+84.4%** [+67.1, +86.8]; min **+81.2%** |
| `repeat_average` (`(L_1 + L_2)/2`) | 0.13977 | **+60.5%** [+40.9, +70.5]; min **+55.7%** | 0.03455 | **+87.3%** [+73.4, +89.5]; min **+84.9%** |

* **When actual step counters (`D_k − D_2` vs `Passage_k − Passage_2`) are supplied.** On `PCDNAmTL`, the 1-parameter `known_division_gated` state equation (`MSE 0.00433`) outperformed `passage_drift` (`0.00934`, gain **+53.6%**, 95% CI **+22.8% to +79.6%**) and 6-feature `statistical_ridge` (`0.00662`, gain **+34.5%**, 95% CI **+6.8% to +74.5%**, min single-line omission **+27.0%**). On physical `log(T/S)`, `known_division_gated` (`0.06314`) outperformed `passage_drift` (`0.09121`, **+30.8%**) and 6-feature `statistical_ridge` (`0.09881`, **+36.1%**, min omission **+29.1%**), with wider whole-line bootstrap intervals spanning zero due to single-assay qPCR variance.

## Reproduce

Open [demo.html](demo.html) directly offline. With Python 3.14 and NumPy 2.5.4 on Linux, run the commands below from the checkout or extracted kit root. The offline replay checks plan digests, cross-archive consistency and the rendered demo in under a second. The optional full source replay downloads about 401 MB of pinned public files into a private cache outside the repository, recomputes both archives and runs 28 independent augmented least-squares checks.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/gate/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_gate
python -m studies.telomere.gate.replay
python -m studies.telomere.gate.replay "$HOME/.cache/telobench-gate" --download
```

## Attribution

- [Sturm et al., *Scientific Data* 2022](https://www.nature.com/articles/s41597-022-01852-y) supplied the [Cellular Lifespan Study dataset](https://doi.org/10.6084/m9.figshare.18441998.v2).
- [Lu et al., *Aging* 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6738410/) supplied Supplementary Data 3 (140-CpG `DNAmTL` coefficients).
- Serial `BJ-CRL-2522` primary and `hTERT` methylation profiles come from NCBI GEO [GSE268145](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE268145).
- Multi-tissue replicative and stress-induced premature senescence profiles come from NCBI GEO [GSE227160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE227160) accompanying [Kaminska et al., *Cells* 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10047656/). Source dataset licenses apply separately from the repository code license.
