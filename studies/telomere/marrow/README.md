# Can telomere length forecast response across aplastic anemia cohorts?

**The pooled Japanese response rate predicted six-month outcomes at NIH
better than four separate rates by baseline telomere length.** This is a
retrospective comparison of published aggregates. The findings in both
papers were known before this exercise. It provides no clinical advice or
estimate of treatment benefit.

## From Japan to NIH

Both papers report response to immunosuppressive therapy by age-adjusted
telomere length quartile. We use each cohort’s own ranks, shortest first.
A quartile requires a reference population. We cannot transfer an absolute
threshold or assign a new person a rank from these tables.

| Quartile | Japanese responses | Forecast | NIH responses |
|---|---:|---:|---:|
| 1 | 2/16 | 14.7% | 26/46 |
| 2 | 6/16 | 38.2% | 25/46 |
| 3 | 12/16 | 73.5% | 27/45 |
| 4 | 13/16 | 79.4% | 26/46 |

[Sakaguchi et al., Figure 2](https://haematologica.org/article/view/7110)
studied children with moderate to very severe disease, measured lymphocytes
by flow FISH and counted partial or complete response.
[Scheinberg et al., Table 1 and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC3721502/)
studied a broader age range with severe disease, measured blood leukocytes
by quantitative PCR and counted those no longer meeting severe disease
criteria. Population, assay and endpoint differences could all matter.
NIH publishes some covariate totals by quartile but these do not give
joint outcomes for adjustment.

Estimate each Japanese probability as (responses + 0.5) / (total + 1)
using Jeffreys smoothing. Apply the same rule once to all 64 children
for the constant prediction of 33.5/65. Neither forecast uses NIH outcomes.
The Brier score averages squared probability errors over the 183 NIH
participants, weighting by the published counts. Lower is better.

| Forecast | Quartile score | Pooled score | Difference (paired 95% interval) |
|---|---:|---:|---:|
| Jeffreys | 0.3131 | 0.2481 | +0.0649 (+0.0266 to +0.1033) |
| Unsmoothed | 0.3217 | 0.2481 | +0.0736 (+0.0328 to +0.1143) |
| Jeffreys, halfway toward pooled | 0.2631 | 0.2481 | +0.0150 (−0.0042 to +0.0342) |

The last two rows check sensitivity. The intervals assume independent
outcomes and fix the training estimates and NIH quartile sizes. For
quartile and pooled forecasts p and q, the paired loss difference for
outcome Y is p² − q² − 2(p − q)Y. Sum each quartile’s sample variance of
this difference times its size, take the square root and divide by 183.
The table uses ±1.96 standard errors. A conservative Hoeffding interval
using each difference’s range of width 2|p − q| gives +0.0118 to +0.1181
for the main comparison. Neither interval covers study selection, changes
of population or uncertainty from fitting again in a new sample.

## What the three-month response adds in Japan

[Narita et al., Table 1](https://haematologica.org/article/view/7582)
directly cross-tabulate both visits. **47/47** three-month responders
responded at six months (Wilson 95% interval 92.4–100%). Among those
without an early response, **13/66** responded later (11.9–30.8%).
These counts stand independently of the figures. This cohort of 113
includes 63 from Sakaguchi, so it cannot serve as independent validation.

Figure 2 splits late responses into 2/32 for short telomeres with no
detectable minor paroxysmal nocturnal hemoglobinuria (PNH) population and
11/34 for everyone else. The authors chose cutoffs using response data.
Treat these groups as descriptive.

**Figure 1 is ambiguous.** Applying its printed labels to the bars gives
approximately 55 and 66 six-month responses across the two panels. Table 1
gives 60. Assuming the two panels’ bar sets were exchanged reproduces
the table totals, three-month Fisher tests and six-month univariate odds
ratios. The methods give a telomere cutoff of −1.21 SD and Table 2 gives
−1.0 SD. The text reports 71% where the reconstruction gives 43/61
(70.49%). Under this assumption alone, the late-response counts in
[results.json](results.json) are 2/32 and 1/13 for PNH-negative, 4/9 and
6/12 for PNH-positive, short then long. This reconstruction has no role in
the NIH comparison.

## Reproduce

Run from the repository or bundle root in a fresh environment. Tested on
Linux with Python 3.14.4.

```sh
python -m pip install -r studies/telomere/marrow/requirements.txt
python -m unittest tests.test_telo_marrow
cache=$(mktemp -d)
python -m studies.telomere.marrow.replay "$cache" --fetch --check
python -m studies.telomere.marrow.replay "$cache" --check
```

The [reader](sources.py) checks pinned SHA-256 hashes before parsing the
two PDFs and NIH XML. Each bar must identify one integer within three
pixels. The [replay](replay.py) compares aggregates at ten decimal places.
Omit `--check` to print JSON. The second run and tests work offline.
