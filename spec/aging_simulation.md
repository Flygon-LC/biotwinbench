# Adult aging simulation pilot 1

[Results](../evals/aging_simulation_v1/LEADERBOARD.md) · [Interactive leaderboard](https://labs.flygonlc.com/aging/bench#simulation) · [Locked plan](aging_simulation_plan.md) · [Submitted programs](../evals/aging_simulation_v1/submissions)

Can a model write equations that reproduce human measurements across scales without seeing the target values in its task? Each entrant received the [same problem](../evals/aging_simulation_v1/packet.json), [arithmetic interpreter](../biotwinbench/challenge/aging_math.py) and [numerical driver](../biotwinbench/challenge/aging_program.py). The driver exposes all conservation rules, input conditions and checks. It supplies no rates, fitted parameters, response equations, labeled examples or test feedback. The separate [Recovery rounds](aging_recovery_v3.md) measure reconstruction of a synthetic model from labeled examples. Their scores cannot be compared with this panel.

## What failed

**Opus passed three of six tests. The other five submitted simulators passed two each.** All six passed telomere length and mutation accumulation. Opus also passed grip strength. No entry passed tissue RNA, arterial stiffness or volume recovery. Abliterated returned no program in two attempts. First-place Opus reported tuning its equations to values it remembered from published studies, possibly including the target studies. Fable also used remembered values. These retrospective results can reward recall.

- Opus missed the recovery test on a single extreme error. It predicted 90.47 points of young muscle recovery at day 14. The published means imply 71.90. The difference of 18.56 exceeded the maximum of 18 even though its mean error of 5.94 was within the limit of 9 and its intervals covered 14 of 15 observations. That borderline failure should be interpreted in the context of a small study.
- Five models had their largest grip error for men at age 20. The reference median there is 78.43 relative to age 30. All five predicted a higher value. In the RNA test the largest miss for five models was the aorta in the oldest band. Each underestimated the observed contrast.
- For arterial stiffness, the simple control had less error than every entrant. Its mean absolute error was 6.02 index points, compared with 10.39 for the closest entrant, Astra.
- Holding cell fractions at age-20 levels reduced arterial error for five of the six entrants. Freezing the site fractions increased Opus's grip error from 1.28 to 13.79 index points. The same change lowered Fable's arterial error from 14.33 to 6.05. A model can rely on cell dynamics and still move farther from the data.
- The leading entry passed half of the tests, above the initial ambition of fewer than one in five. We retained the original tolerance settings. No entrant passed all six. The data do not identify the individual enzyme rates.

## What actually runs

Eleven coupled tissue compartments each carry eight values from age 20 to 90. The program initializes length, cumulative somatic burden, fractions of healthy, stressed, arrested and vacant sites, and two free latent states. The entrant specifies annual damage and cell transfers, the relationship between cell states and tissue or organ measurements, and a daily recurrence for post-loss volume. The mean arrested fraction connects compartments. The entire state advances simultaneously each year. For each acute series the annual state is held at the starting age while the volume deficit and one auxiliary variable evolve daily.

The driver fixes the bookkeeping. It adds the difference between effective telomere extension and loss to length. It adds background mutations and the fraction of copying errors that escape two correction stages to mutation burden. Annual site transfers move through stress, recovery, arrest, clearance and replacement. Each group has one compartment even when the measurement represents a particular cell subset. Both sex settings carry every compartment. We use the female setting alone for ovary measurements. This is a standardized mathematical scaffold, with no explicit anatomy, sequence-level enzyme kinetics, clonal populations or detailed immune cell types. A full human simulation remains an open goal.

The interpreter accepts bounded arithmetic expressions and never runs entrant Python. The code rejects invalid arithmetic, nonpositive organ outputs, negative flows, out-of-range correction fractions, cell spending above the available pool, site imbalance beyond 1e-9 and invalid volume gaps. It tests a shorter telomere stock, extra mutation burden and a single redistribution of healthy liver sites into arrest in separate synthetic runs. The two molecular probes must affect cell fractions. The arrest pulse must affect local RNA, remote grip and pulse wave velocity as well as both types of recovery. The [driver](../biotwinbench/challenge/aging_program.py) specifies ages, windows and additional stress runs. A difference above 1e-8 suffices. These checks establish sensitivity and accounting across the tested conditions only. A latent clock and weak connections can pass. They do not enforce a biologically correct direction or magnitude.

## Where the 75 comparisons come from

The [builder](../scripts/build_aging_simulation.py) reproduces [every target](../evals/aging_simulation_v1/observations.json) in packet order. We used publicly available summaries with no individual patient records. All age profiles and molecular rates here compare groups. Ages, collection methods and study populations differ between sources. Shared donors, fitted curves, common denominators and repeated visits make the 75 values dependent.

| Test | Count | Mean error limit | Human comparison |
|---|---:|---:|---|
| Telomeres | 8 | 0.35 kb | Mean length and four decades of net loss in each of four tissues |
| Mutations | 4 | 5 per year | Average somatic accumulation in four tissue compartments |
| Tissue RNA | 24 | 0.12 log₂ units | CDKN2A contrasts in three adult age bands across eight tissues |
| Grip | 12 | 3 index points | Two sex-specific curves, each relative to age 30 |
| Arterial stiffness | 12 | 4 index points | Carotid–femoral velocity relative to age 30 |
| Recovery | 15 | 9 points | Percentage of the initial volume deficit closed at each visit |

**Telomere length.** [Daniali et al., Table 1 and results near Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3615479/) compared tissues from 87 adults aged 19–77. For leukocytes, skeletal muscle, skin and subcutaneous fat we use the reported group means as proxies at mean age 44. For an age-20 to age-60 difference, multiply the positive annual shortening slopes in bp by 40 and divide by 1,000. Slope standard errors of 6–7 bp/year translate to 0.24–0.28 kb over 40 years. No one was followed for four decades.

**Somatic burden.** We compare each program's increase from 20 to 70 divided by 50 with [Mitchell et al.](https://www.nature.com/articles/s41586-022-04786-y) for blood stem and progenitor cells and [Blokzijl et al., Figure 1b](https://www.nature.com/articles/nature19768) for colon, small intestine and liver. The latter three are approximate centers calculated as midpoints of the published 95% intervals, rounded to two decimals. The intervals are 26.9–50.6, 25.8–43.6 and 11.9–60.1 in that order. See also the [author's thesis, pp. 91–92](https://dspace.library.uu.nl/server/api/core/bitstreams/86626336-b03c-460f-b2ef-db9885752e12/content#page=93). The limits are wider than the scoring tolerance. Age ranges differ and some include childhood. The model uses a tissue proxy for multiple cell populations. Leukocyte length and stem cell mutations are distinct measurements.

**RNA.** We reuse the [GTEx v8 test half](aging_rna.md) containing 438 distinct donors. The target is the change in mean log₂(1 + TPM) for CDKN2A from 20–39 to each later decade through 69, separately in aorta, spleen, liver, lung, skeletal muscle, transverse colon, suprapubic skin and ovary. The model weights integer ages equally. Bulk gene expression can reflect cell mixture and sampling effects. It cannot directly count senescent cells, separate transcripts or measure clearance.

**Organ curves.** We use [Dodds et al., Table 2](https://doi.org/10.1371/journal.pone.0113637) and [Bia and Zócalo, Table 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC7827252/), both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each source and simulated curve is divided by its own value at 30 and multiplied by 100. Omit that anchor. Grip uses male then female medians at ten-year intervals. Arterial velocity uses the combined cfPWV_Real_SCOR median at five-year intervals. All grids start at 20 and end at 80. These checks measure shape only. See [organ study notes](aging_organs.md) for sampling limits.

**Volume recovery.** Each value is calculated as `100 × (visit − post) / (pre − post)` using group means. The packet reveals the starting relative loss. [Rejc et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5813607/#tjp12761-tbl-0002) supply young and older control quadriceps MRI after 14 days of retraining. [Everson et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3600052/#T2) supply three liver CT volume ratios. [Pomfret et al., Table 3](https://www.hods.org/pdf/content/Liver%20Regneration%20and%20Surgical%20Outcomes.pdf#page=3) supply five visits each for female then male donors. Each visit has equal weight, so liver accounts for 13 of 15 observations. Group sizes vary, some starting values are estimated and recovery of volume can differ from functional recovery. See [series limitations](aging_longitudinal.md).

## Scoring and replay

Each valid program declares a common symmetric 80% interval half-width per test, positive and at most twice the mean error limit. To pass a test it must meet the mean limit, stay at or below twice that limit on every absolute error, and cover at least three quarters of the observations. Limits are inclusive. The tie-break is the equal-weight mean of each test's mean absolute error divided by its limit, rounded to nine decimals. Remaining ties use alphabetical model identifiers. We chose thresholds after inspecting sources and before any model run. They measure agreement with these particular summaries. Narrow scientific confidence intervals and rank certainty cannot be inferred.

The [prediction archive](../evals/aging_simulation_v1/predictions.json) includes the mean interval score, twice the radius plus ten times the distance outside the interval, averaged across values. Lower is better. This diagnostic penalizes wide intervals. The ranking itself rewards coverage and offers no incentive to narrow a permitted interval. The two unranked controls use radii equal to 1.5 times tolerance. One assumes no change, and the other runs [simple equations](../evals/aging_simulation_v1/simple.json) through all gates.

Run from the repository root with Python 3.11 or later. No network or third-party packages are required.

```sh
python3 -m scripts.build_aging_simulation
biotwinbench aging-simulation --check
biotwinbench aging-simulation --submission evals/aging_simulation_v1/simple.json
biotwinbench aging-simulation --trajectory evals/aging_simulation_v1/simple.json > states.json
```

For a new local hypothesis, copy the example, replace its equations and run the third command with the new file. The last command exports all annual states and flows plus daily volume recovery from day zero, without opening the file of human outcomes. The labels are now public, so such runs are for development. The archived pilot is closed.

## Can the measurements identify the equations?

A [regression test](../tests/test_aging_simulation.py) changes the simple simulator's telomere loss and extension by the same amount. It also changes both correction fractions while holding their combined escape probability fixed. The resulting program passes the same checks and reproduces all 75 projections to nine decimal places. Even perfect scores would leave the relative contributions of telomerase, polymerase proofreading and later repair unresolved.

After collecting feedback about weak coupling, we added an unranked sensitivity check. Repeat the baseline with all four cell-site fractions held at age-20 levels. Shared load then stays fixed too. Calendar age, molecular stocks and both free states can still evolve. Recompute the grip and arterial indices including their normalization. In each program's `frozen_cell_pools` record, `mean_change` is the mean absolute difference from its original predictions, and `frozen_mae` measures agreement with the same human data. A null result means the alternative run broke a constraint. This diagnostic tests dependence on simulated cell turnover, without proving that dependence is causal in people.

## How independent was this test?

We locked the rules, the two public driver files, the control and a digest of the assembled outcomes in commit `2043374` before sending packets. Each entrant had its own working directory on the same host. We relied on instructions to restrict access. We kept the combined reference file out of the shared workspace during collection. Some source data already existed in this repository and all studies had been published. Opus and Fable described setting parameters from remembered studies. Baseline losses and visit schedules can identify a study. Opus also reported automatically supplied project context without outcome values. This pilot measures a mixture of modeling, implementation and recall. It cannot establish generalization to unseen cohorts.

The [run log](../evals/aging_simulation_v1/plan.json) records requested and provider-reported model identifiers where available, wall times when available and the exact submission digests. A missing reported identifier means the provider did not return one. Wall time includes any gaps between execution segments. The administrator uses the same model family as the Astra entry. That entry came from a fresh context. The six-minute target was soft. We did not equalize inference budgets. Abliterated returned no program on its first attempt. It received the same packet and instructions on a second attempt, without grade feedback. That attempt also ended without a file, so the entry is unranked.

Entrants flagged several design limits. Acute muscle sensitivity to a simultaneous remote pulse specifically requires a response to shared load, excluding slower pathways alone. Intervals can be widened without a rank penalty. A prior study may be recognizable from its time grid. We preserved the locked criteria and added diagnostics alongside the scores. A future prospective test would require independently collected outcomes unavailable to entrants, a scoring rule that rewards calibrated uncertainty and measured perturbation effects with meaningful magnitudes.
