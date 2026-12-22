# OntogenyBench v0.5.0

OntogenyBench asks how information and conserved quantities travel through a sequence of synthetic developmental models. In the last task, the inherited dose stays fixed while the parental origins of the alleles change. The solver recomputes two distributions of completed births and accounts for paths still undelivered at the horizon.

Each task is independently solvable from its prompt and named files. The last task repeats the relevant equations with fresh inputs. Its growth and birth rules overlap with 21 and 23, so errors across these tasks can correlate. The suite has **24 tasks**, **485 numeric outputs** and a registry home in **L5_cross_organ_coupling**. Macro-layer scoring uses each task’s layer below. Its stages add no organ or separate registry rows.

## Run and reproduce

From the checkout root with Python 3.11 or newer, run

```bash
biotwinbench simulate --engine development --list-protocols
biotwinbench simulate --engine development --protocol inheritance_to_birth --seed 42
python3 benchmarks/ontogenybench/compute_gold.py
python3 benchmarks/ontogenybench/verify.py
```

The simulator returns independent illustrations of the stage models. The seed selects the chromatid in `meiotic_inheritance` and sets cell exposures and weights in `blastocyst_to_villi` and `inheritance_to_birth`. The other three protocols use fixed inputs and return the same result at every seed. Each ledger balances the sum of its `inputs` against the sum of its `outputs`. For the two final arms, onset mass equals in-labor plus delivered probability. Onset-free probability accounts for the rest.

| Protocol | Tasks | Stage |
|---|---|---|
| `meiotic_inheritance` | 01–02 | Reciprocal exchanges and germline erasure and writing |
| `zygote_to_morula` | 03–08 | Activation, first mitosis, cleavage synchrony, RNA and imprint regulation |
| `blastocyst_to_villi` | 09–12 | Cell contacts, competing lineages, clonal X choice and placental budgets |
| `axis_to_organs` | 13–18 | Spatial signals, migration, closure, segmentation, heart and airway models |
| `fetoplacental_balance` | 19–22 | Reservoir transfer, shunts, substrate allocation and aggregate growth data |
| `inheritance_to_birth` | 23–24 | Onset, delivery delays and reciprocal inheritance with matched supply |

[compute_gold.py](compute_gold.py) reads only public inputs. [verify.py](verify.py) exports a temporary blind packet and runs [replay.py](replay.py) with isolated Python, standard library only, reversing the input row order. It independently checks the five design examples, the released task 15 closure trajectory, all exported keys, grading, invariants, data hashes, refinement and the 300 calibration cases. [build.py](build.py) regenerates the synthetic fixtures, suite, example submissions and manifest offline. It requires the pinned WHO extract and overwrites generated files. [calibrate.py](calibrate.py) runs just the paired calibration trials.

## Scoring and interpretation

| Tier | Task suffixes | Count |
|---|---|---:|
| Control | 01, 02, 04, 07, 08, 20, 22 | 7 |
| Frontier | 03, 05, 06, 09–19, 21, 23, 24 | 17 |

The seven controls test arithmetic or explicit routing and event rules. The other seventeen involve disclosed dynamics, coupled pipelines or inverse calculations. In the [v0.5.1 blind pilot](../../evals/ontogeny_pilot/README.md) all three agents passed every provisional task, so all ten remain Frontier. Report refusals separately from wrong answers on the leaderboard, preserving the attempted and total task counts. Keep v0.4 results on their original denominator. The Flygon Labs registry uses `implemented_v0.5`.

| Scientific scale | Local tasks |
|---|---|
| L0 molecular machinery | 01 |
| L1 regulatory epigenome | 02, 06–08, 11 |
| L2 organelles and bioenergetics | 03 |
| L3 cellular fate and ECM | 04–05, 09–10, 13–14 |
| L4 organ systems | 12, 15–19 |
| L5 cross-organ coupling | 20–24 |
| L6 conservation and scope | All tasks |

Use `synthetic-benchmark-data` for the synthetic records in 01, 04, 05 and 06, `human-observational-cohort` for 22, and `mathematical-model-property` elsewhere. The examples show the flat `values` object, claim scope and rationale. Task 19 also requires two disjoint parameter lists. Each prompt specifies the required concepts. A detected overclaim or conservation failure caps the score at 0.25. Text rules catch limited forms of affirmative claims and cannot establish the validity of an explanation.

The parental germline precedes fusion. The later germline reserve belongs to the conceptus. Distinguish hours since fusion, the compressed synthetic model hours in 06, dimensionless local time, days after fertilization (PF) and completed gestational weeks (GA). The synthetic clock convention is GA days = PF days + 14. The WHO rows retain their reported GA weeks. The synthetic models use hypothesis-driven parameters and substrate equivalents. They cannot support individual forecasts, selection decisions, diagnosis, treatment or pregnancy-safety advice. No adult aging, mutation prediction or intervention score enters the computations.

## Numerical and leakage controls

- Use simultaneous binary64 RK4 on the specified grid. Hold discontinuous forcing through the fourth stage, land, apply events and observe. Flux states use the same stages. Thresholds use the first qualifying sampled tick. The exact-fraction tasks are 02, 05, 07, 11, 18, 20 and 22. Task 05 takes a square root only for the reported dispersion. In 24, carry the germline and preimplantation marks as fractions until expression.
- All relative tolerances are zero. Discrete keys are exact. Continuous allowances cover at least ten times the measured step-halving drift. The refinement keeps observation ticks and forcing breaks fixed. Linear, sum and ratio checks allow at least ten times the largest operand tolerance and propagate worst-case rounding through coefficients and denominators. The verifier also tests six-decimal rounding in 24.
- Task 13 uses a source of 0.633 on each edge-source site and gain 1.29. It reports total exposure at times 8 and 16 and terminal exposure at sites 8 and 16. Task 16 uses a phase slope of 0.0614 radians per site. The minimum sampled threshold distance is 0.001266 in task 03. Task 15 has a separate timing check. Task 22 retains exact tied maxima and takes the earliest GA week. Additional transient checkpoints in 03, 15 and 24 make plateau substitutions testable.
- In 15, stiffness varies across three bands while initial gap, preferred gap and bend stay fixed. The build rejects a case if mean stiffness, a constant stiffness of 1.4 or ignoring site indices reproduces either arm. It also rejects any closure within two ticks of an observation on either integration grid. At observation ticks 95 and 187 the nearest closures are four ticks away in the central arm and three in the shifted arm.
- SHA-256 separates task, file, case, purpose and path streams. Synthetic rows sort on salted hashes, then opaque IDs are assigned where needed. Explicit times, paths, slots, site coordinates and event indices retain their semantics. Matched histories stay together. The RNA queries omit the channels to be predicted. The final case supplies primitive inputs and no intermediate trajectory.
- The auditor compares every numeric default protocol result against every task target. It checks input literals, including a closest-value copying probe, with explicit exceptions for passthroughs and discrete alphabets. It also substitutes equilibrium or plateau values and constructs additive predictions from separate changes to supply factors in 21, mass and lag in 23, and each parental bit in 24. Numeric probes receive valid rationale and scope.
- Each calibration row uses 50 independently seeded cases with the declared model and fixed tolerances. The oracle uses a separate solution method. Task 05 uses a fixed jitter scale of 1 and a comparison scale of 1, 1, 3, 4, 5 across successive depths, with an RMS threshold of 2.7 ticks. Calibration draw 32 lacked a required crossing and was replaced before either solver was graded. Rates are empirical whole-task pass rates. The open examples and sources remain available for memorization.

| Task | Independent calculation | Shortcut | Oracle | Shortcut passes |
|---|---|---|---:|---:|
| 05 | Generation traversal | Doubling without arrest | 50/50 | 0/50 |
| 06 | Linear RK4 propagation polynomial | Omit the late input | 50/50 | 0/50 |
| 11 | Enumerate founder assignments | Independent tissue choices | 50/50 | 0/50 |
| 18 | Low coefficients and conditional moments | Average offspring law | 50/50 | 0/50 |
| 23 | Delay the cumulative onset curve | Treat onset as birth | 50/50 | 0/50 |
| 24 | Reverse locus tracing, closed mark updates and reduced pool balances | Ignore phase | 50/50 | 0/50 |

## Data attribution

[WHO Table 11](https://doi.org/10.1371/journal.pmed.1002220.t011) © 2017 Kiserud et al., [PLOS Medicine](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002220), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [extract](data/22_who_efw.tsv) retains combined-sex GA weeks 14–40 and P10, P50 and P90 in integer grams, with thousands separators removed. Separate XML and PDF transcriptions agree on all 27 rows. The [2017 correction](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002284) and [2021 correction](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1003526) leave Table 11 unchanged. [PROVENANCE.json](data/PROVENANCE.json) records the source and extract hashes, units, row counts, generation version, release diagnostics and calibration rates.

## Related challenges

[Seeded inverse tasks and adaptive experiments](../../spec/challenge.md) extend the fixed cases. [Observed challenges](../../spec/observed.md) cover grouped expression, recombination, X-inactivation skew and bounds on age associations. These are independently scored.
