# Procedural challenges

BioTwinBench has two independently scored paths. The fixed suite collection preserves the historical results. The procedural path generates a fresh packet from a private seed. An evaluator can grade a packet offline on a second machine using the same revision, suite order and seed. The calibration gate checks numerical solvability and named shortcuts. Only blind contestants measure model difficulty.

## Generate and grade

Use Python 3.11 or newer and an editable install from the repository root. These commands use a public demonstration seed. Choose a new output directory for each packet.

```sh
biotwinbench export-blind --seed example -o exports/demo --suites polfidelitybench telobench
biotwinbench grade-challenge answer.json --seed example --suites polfidelitybench telobench
biotwinbench audit --challenge
biotwinbench audit --biophysics
python3 -m biotwinbench.challenge.bio_panel --audit
```

For a live evaluation, pass `--seed-file /path/outside/checkout` instead. Generate a fresh seed using, for example, `python3 -c 'import secrets; print(secrets.token_hex(24))'` and redirect it to a private file. The reader requires at least 16 bytes in lowercase hexadecimal. Format validation cannot determine whether an operator generated the bytes randomly. Keep the file, source checkout, working directory, calibration tools, prior solutions and grader private. Supply the public packet and accompanying files to each contestant in a clean, offline workspace. Both the fixed and procedural exporters refuse nonempty destinations. The fixed exporter defaults to `exports/blind_packets`, keeping archived packets intact. Keep the interpreter version and platform fixed within a round. Float serialization differences can affect packet IDs.

Keep `ATTRIBUTION.txt` alongside `blind_tasks.json` when distributing the fixed OntogenyBench suite or a biophysics draw. The notice credits the source data and describes the transformations. It is separate from the graded input and does not affect packet IDs. The four `observed` challenges carry their credits inline in `observations.attribution`. For fixed suites also retain the referenced data files.

Use the [biophysics selector](biophysics.md) on its own. Its answers use a flat `scores` object with one probability per `score_keys` entry. The other procedural selectors use the format below.

The top level of an answer contains the exact `packet_id` and an `answers` object keyed by task ID. Each answer contains the requested `claim_scope`, a rationale of at least 30 characters describing inference and limitations, and `values` with one finite JSON number per key in `absolute_tolerances`. A task passes only when every check passes. A zero tolerance means exact equality. The grader checks scope, rationale length and selected affirmative overclaims. It cannot verify that a rationale is scientifically sound. Explicit refusals use `{"refused":true}`. An absent or incomplete numeric answer is missing. Both are separate from attempted failures.

## Inventory

| Selector | IDs | What changes between draws |
|---|---|---|
| `polfidelitybench` | `pol_x15`–`pol_x18` | Founder allocation and handoff, joint partition and rebound, phase-dependent repair queues, delayed collision renewal |
| `telobench` | `telo_x19`–`telo_x21` | Exchange and trimming across 92 ends, conditional three-generation inheritance, branching and strand-specific debt |
| `ontogenybench` | `ont_x1`–`ont_x8` | Relay, closure, reciprocal phase, founder dependence, branching, delayed commitment, transport and delivery under detector memory |
| `wholebody_organs` | `life_x1`, `life_x2` | Childhood dynamics and selection into a synthetic registry |
| `discovery` | `pol_d1–2`, `telo_d1–2`, `ont_d1–2` | Hidden transport, passage time, end runs, correlated sister outcomes, biased tree mixtures and rotational pooling |
| `reconstruction` | `pol_b1`, `telo_b1`, `ont_b1`, `link_b1` | Anonymous ring traffic, censored end genealogy, paired tissue mosaics and selection on phase pairs |
| `multiplex` | `pol_m1`, `telo_m1`, `ont_m1`, `link_m1` | Detector mixing, group reversal rates and noncommuting cue matrices |
| `pulses` | `pol_p1`, `telo_p1`, `ont_p1`, `link_p1` | Sparse interactions and timing in histories with matched exposures |
| `observed` | `ont_real1`–`ont_real4` | Grouped cross-validation splits, estimator settings and a sensitivity envelope on public aggregate summaries |
| `biophysics` | `pol_bio1`–`4`, `telo_bio1`–`4`, `ont_bio1`–`4` | Fresh matched real-assay panels with rotated coordinates or strand flips |

New packets show the parentheses in `ont_x1`. The retired inverse pilot has a `legacy.json` marker for exact replay of the earlier wording, where only the relay term was divided by the inhibition factor. The production rate is `source + (relay * H(A,.35)) / (1 + B)`. The calibration measurements distinguish the two readings.

The first 17 are **inverse controls**. Their prompts specify the model family and its rules. A good solver can search the parameter settings using calibration data, then project the withheld query. The [pilot](../evals/PROCEDURAL.md) measures the limits of this approach. The [observed tasks](observed.md) use published tables. Keep these separate from [private aggregate holdouts](holdout.md). The latter require authorized measurements, remain under the operator's control and use continuous error metrics.

The six **discovery tasks** specify a broad class of hidden mechanisms and provide calibration measurements. The solver must find a representation that predicts new histories. No list of candidate parameter values is supplied. Each case has two paths, one with a known hidden system to generate ground truth and one that recovers the required predictions from public data alone. Internal state labels can be arbitrary. Only identifiable predictions or contrasts enter the score.

The four **reconstruction tasks** couple an inverse problem to a forecast. They use synthetic laws. Their probabilities have no clinical interpretation.

* `pol_b1` gives reflection-averaged measurements of a ring. Recover site probabilities and predict a collision-free population, subject to a halfway observation and a winding constraint.
* `telo_b1` gives only centered tip burdens among trees with no reports and their retention fractions. Recover the branching law, condition on exactly two reports, and exchange sister increments on the same realized histories.
* `ont_b1` uses agreement between anonymous pairs of observations to infer contact preferences. Predict winding, joint occupancy and conditional covariances on a periodic sheet.
* `link_b1` reports only pairs whose phase bins are sufficiently far apart. Recover probabilities before selection and forecast a 92-end tail event after conditioning on a separate tag from the same founder.

The first three have exhaustive comparisons on smaller systems. For the fourth, a test with different mixture weights recovers withheld diagonal and adjacent probabilities. Each public recovery path uses the released observations. The mosaic generator checks that its recovered forecasts agree with the hidden answers to within one hundredth of the scoring tolerance.

The four [multiplex tasks](multiplex.md) pair a common population recovery problem with four different long-history forecasts. The panel supplies only single- and double-cue instrument readings and short checks. Detector calibrations and state coordinates stay hidden. The reference recovery uses only the instrument readings.

The four [pulse timing tasks](pulses.md) ask for responses to unseen histories with identical per-channel exposure histograms. The reference estimator knows the candidate model families. The public packet gives qualitative priors, windows and example measurements. Scores measure prediction on synthetic data.

## Calibrate and evaluate

The suite-level SHA-256 stream separates draws by version, seed and family. The same family has the same inputs in a subset export. Task generators may reject ambiguous inputs or numerical near-ties. A failed calibration draw must fail the audit. Never discard or redraw a model's failed or successful attempt to meet a target.

Before packet release, `link_b1` and each multiplex task try at most 16 candidates from that task's seeded stream. Rank or stability failures advance only that task's stream. If all 16 candidates fail, generation stops with an error. The seed and the other tasks stay fixed.

The release audit evaluates `calibration/0` through `calibration/49`. On each synthetic case the reference solver has to recover the complete target. It uses the observations and may reuse the forward model. Separate methods and small independent examples cover selected computations. This does not establish that a second implementation has independently verified every numerical operation.

A task-specific simplification and eight generic controls must all fail. The controls use nearest observed row, mean response, additive marginal fits, ridge regression, a quadratic basis, a directional rational approximant, a one-pool exponential relaxation and a tanh network with fixed random features and fitted readout. Controls receive correct non-regressed fields to test whether the modeled subset alone rules them out. The four observed cases have no single regression query and use only their specific simplifications. A 50/50 reference pass and 0/50 per applicable control is necessary for a new procedural promotion, with blind model results also required. No historical tier is promoted by this gate. CI regenerates the [report](../evals/challenge_calibration.json) and checks the entire task inventory. A new fixed Extreme or Apex task needs a synthetic procedural counterpart with the same ID, prompt and gold on `calibration/0`. Archived tier assignments are recognized by suite, ID, prompt and tier.

Create a plan and five fresh discovery packets using the command below. The opaque labels are examples. Record the provider, exact model version, tools and settings associated with each label before running contestants.

```sh
python3 -m biotwinbench.challenge.panel exports/round --prepare --public-dir exports/share --suites discovery --models solver_a solver_b
```

Both parent directories must exist. Transfer only the contents of `exports/share/` to each solver. Use an isolated account or machine with no access to the operator directory. Separate directories alone do not enforce isolation. Omitting `--public-dir` places the packet tree in `packets/` under the operator directory for local testing. To configure the round by hand, prepare an operator-only `plan.json` containing a list of at least five independently generated private seeds in `seeds`, a list of distinct model slugs in `models`, and the ordered list of selectors in `suites`. Select the panel before sending packets. For each model store `<model>/0.json`, `<model>/1.json` and so on in the plan directory, in seed order. Do not let solvers read the plan. Run the following command after freezing submissions.

```sh
python3 -m biotwinbench.challenge.panel /path/to/round
```

Generated plans record the ordered packet IDs in `packets` and private answer keys in `grading_keys`. Never release the plan during an evaluation. Grading stops on a changed packet ID, task inventory, answer schema or grading rule. A regenerated answer may differ by at most one hundredth of its absolute tolerance to accommodate floating-point drift. Exact targets must still match exactly. The grader uses the original saved values. Manual plans should include the ordered packet IDs and grading keys for the same protection. Older plans remain readable. The three initial pilots pin only the public IDs because their original private keys were never saved.

Record any protocol violations in an operator-owned `exclusions.json` object mapping model slugs to reasons. The grader preserves raw results, adds an exclusion reason without replacing the measured result, and prevents the panel from certifying the target.

The primary measure is the fraction of whole tasks passed. We also report complete numeric matches, mean partial credit and the population standard deviation of pass rates across draws. Each model must complete every draw. On each draw at most one quarter of tasks may have every numeric target correct, even if a correct calculation failed a text check. Malformed submissions and packet ID mismatches are marked invalid and count as incomplete. Valid draws of all participants are still graded. A failed or incomplete panel returns exit status 1. Five draws from the same solver are dependent. The decision covers only those models, those draws and that protocol. Neither a shortcut failure nor a provider refusal is evidence of a 25% ceiling.

## Adaptive experiments

[Inquiry](inquiry.md) is a separate experiment-design test with a budget of nine experiments and a prospective challenge. Run `biotwinbench inquiry --seed demo --reference` for an example. See the [paired life-course protocol](life_course.md) for the linked simulation and population checks.


```sh
biotwinbench experiment pol_x8 --seed-file /path/to/private-seed
biotwinbench experiment telo_x8 --seed-file /path/to/private-seed
biotwinbench experiment ont_x --seed-file /path/to/private-seed
```

The operator owns one process per task and contestant. Connect only its input and output to the contestant, with no process restart. Read the first line for the eight possible mechanisms, a calibration drive, a forecast drive, sensor choices and rules. Send a line such as `{"query":"0"}` and read the response before choosing the next sensor. At most three different sensor readings are available. End with integer `model` and `tick` fields. Both must match. Each generated sensor set admits an adaptive solution. No static triple can separate all eight mechanisms. These three experiments are scored separately from one-shot submissions.

## Development to adult physiology

```sh
biotwinbench simulate --engine lifecourse --seed 42
```

The original and reciprocal birth ledgers supply a mass proxy and imprint model output. The telomere engine supplies 92 baseline end lengths and the polymerase model supplies an escape fraction. The explicit bridge in [lifecourse.py](../biotwinbench/simulators/lifecourse.py) defines synthetic nephron, end-length, mosaic, follicle and imprint states, updates them annually for 20 years and seeds six state variables in the adult engine. The adult trajectory is conditional on reaching age 20. Only the adult engine calculates survival. Existing adult-only calls retain their original initialization. The bridge has no human outcome calibration and cannot support clinical decisions.
