# TeloBench • Six donors, three perfect scores

[Open the offline demo](demo.html) · [Clones and controls](../reserve/CLONE_RESULTS.md) · [Forecasting future growth](../reserve/README.md) · [Historical prediction](../reserve/HISTORICAL.md) · [Transfer results](results.json)

A simple rule using telomerase activity identified the cell population with more cumulative growth in six selected pairs. Two other markers tied it after we searched the data. The activity rule held up better when we reduced the training set. A separate test with observations made strictly before the target found only a small, uncertain gain once we included growth history. **We have a useful benchmark for testing claims about biological links. The evidence for a general forecasting improvement remains weak.**

These are retrospective analyses. They do not change any BioTwinBench scores. The research demo contains aggregate results only. The plans have local checksums, no independent timestamp or blind validation. We used previously available data and saw some outcomes during source inspection. No result here tests treatment safety, a polymerase mechanism or aging reversal.

## Run everything

Use Python 3.14 and run these commands at the repository or extracted bundle root. Choose a private cache outside the project. One command refits all nine analyses from the licensed public tables and figure, checking their SHA-256 hashes and comparing aggregate results. The first run needs internet access for seven files. Omit the download option for offline replay.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/clocklink/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_clocklink tests.test_telo_reserve
python -m studies.telomere.clocklink.verify "$HOME/.cache/telobench-clocklink" --download
```

To regenerate the HTML from saved aggregate results, run `python -m studies.telomere.clocklink.view`. The standalone demo works without an internet connection. For the two human studies alone, run `python -m studies.telomere.clocklink.replay "$HOME/.cache/telobench-clocklink" --download --check`. Individual scripts print only aggregates without the check option. No API tokens, emails or participant files are needed from the reader.

## When the outcome is a later measurement in the same person

We tested whether information from one aging marker improves a later reading of another beyond what the relevant starting values already predict. The available cohorts differ in age, tissue, assays and timing. Their differences make this a demanding test of portability.

* [Etzel et al.](https://doi.org/10.1016/j.isci.2026.116546) • [BEE data, version 1](https://doi.org/10.6084/m9.figshare.30005287.v1). Saliva telomere length, PhenoAge and GrimAge2. Of 130 rows with a telomere result, 96 have repeated lengths. The paper reports 80 people with repeats and 210 methylation observations, while the sheet has 208 complete clock observations. We used the file as supplied. We required all three measurements at two visits and treated each eligible row as one person. The first complete pair is pregnancy to early postpartum for 51 mothers, pregnancy to later postpartum for 12 and early to later postpartum for 11. Use wave indicators because one recorded early age gap is implausible. No actual dates enter the reader.
* [Li et al.](https://elifesciences.org/articles/51507) • [SATSA supplement 2](https://pmc-oa-opendata.s3.amazonaws.com/PMC7012595.1/elife-51507-supp2.xlsx). Blood telomere length, PhenoAge and GrimAge. The 275 eligible adults belong to 167 families. We used elapsed years as a supplied forecast horizon. We used SATSA for other questions before this comparison.

We give each person one forecast. Person or family groups remain intact across five repetitions of five outer folds and four inner folds. Terms for age, sex and timing accompany the starting measurements. We predict negative log length or each methylation clock in years minus **starting** age. This subtraction is a change of coordinates. It does not estimate age acceleration. We do not compare raw lengths across laboratories or claim the clock versions are identical.

For the telomere target, the reduced model gets starting length. For the two clock targets it gets both starting clocks. We transfer the other cohort's standardized slopes for the missing block. The destination then refits all remaining coefficients using only its training groups. This requires local outcome data for calibration. A matched control swaps the contribution from the additional marker with that of a nearby held-out person from another family. It is a diagnostic of person specificity. See the [plan](PLAN.md), [simulator](../../../biotwinbench/simulators/telomere_clocklink.py) and [reader](sources.py).

### Percentage decrease in mean squared error

Positive favors the imported link. Clock scores average two separate percentage changes. Brackets are paired 95% percentile intervals from 2,000 resamples of people or families with predictions fixed. Model selection, uncertainty in source coefficients and training variation are outside these intervals. The omission check also holds fits fixed.

| Target cohort | Added information | Versus reduced | Versus matched swap | Versus quadratic | Versus expanded | Versus local full |
|---|---|---:|---:|---:|---:|---:|
| Mothers | Clocks → length | −6.82 [−56.14, 0.41] | −5.89 | −3.13 | −7.80 | −7.93 |
| Sweden | Clocks → length | +0.17 [0.04, 0.31] | +0.20 | +1.35 | −0.18 | −2.25 |
| Mothers | Length → clocks | −0.32 [−0.74, 0.16] | −0.10 | +1.32 | −13.95 | +0.08 |
| Sweden | Length → clocks | −0.47 [−1.23, 0.24] | −0.83 | +4.81 | +2.67 | +0.35 |

The expanded reduced model adds baseline health measures in Sweden and estimated cell composition, pace, gestation and health measures in BEE. It never uses future biomarkers. The local full model can learn every link in the destination. The tiny gain in Sweden loses to both stronger controls. Only the PhenoAge component showed a small average gain from adding length in each study. Neither block passed the joint rule.

For any weight w between zero and one on the imported forecast, the percentage improvement over the reduced model is exactly a w − b w². The coefficients are saved in the archive. On these forecasts, even choosing w after seeing the outcomes cannot make the same block improve both studies. This limit applies to this blend alone. The women-only diagnostic for length → clocks allows a best shared minimum gain of 0.004%.

[Additional checks](SENSITIVITY.md) omitted the unusual age gap, restricted BEE to the 51 prenatal to early postpartum pairs, or transformed each outcome and baseline marker to percentiles within each training fold. The best common gain was zero in all three checks. Restricting BEE to the single interval changed the Swedish length result to a 14.70% loss. Reusing these observations and changing fold composition limits interpretation.

## What would change the conclusion?

The most useful independent test would contain an assay at a known starting point, a growth measurement at that point, and subsequent outcomes on an unselected set of donors. Freeze the model and refitted controls before those outcomes are available. Require improvement beyond actual prior growth or prior function, with donor-level uncertainty. Neither a cross-sectional association nor a retrospective exercise in six selected pairs establishes that claim.
