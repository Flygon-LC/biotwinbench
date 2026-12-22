# Discovery evaluation record

**The initial highest-tier pilots were too easy for the proposed target.** An agent could often translate the instructions into a solver. On the stress packet GPT-6.2 Sol solved all ten cases in each of eight families and none in the other two. This finding motivated separate [hidden-system and measurement tests](#withheld-equations-and-measurements).

The [protocol](../../spec/discovery.md) distinguishes 300 paired slots from 600 individual responses. All numbers below are engineering measurements. They do not estimate progress toward curing aging. These pilot packets are retired and unsuitable for new blind comparisons.

## Complete stress run

On a fresh [600-response packet](full/results.json), **GPT-6.2 Sol passed 539/600, scored 88.11/100 and failed the internal standard**. It passed 179/200 Discovery, 180/200 Research and 180/200 Breakthrough responses. The tiers did not separate this candidate. All ten highest-tier blocks were 18/20.

| Family | Passed / 60 |
|---|---:|
| Hidden mixture, causal inference, multimodal, population, replication, theory, ambiguity and coupled trajectories | 60 each |
| Long-horizon marathon | 59 |
| Later-cohort forecasting | 0 |

The 90% paired interval for the composite was 87.99–88.24. The minimum-suite pass rate and its lower bound were both zero. High scores in other families could not override those gates. The operational Understanding and Discovery fractions were 0.858 and 0.936. These are simulator-based scores and do not establish independently validated discoveries. The interval covers slot resampling within this packet and understates broader scientific uncertainty.

The full pilot used fresh sessions after the receipt fix. Both candidates received the same hints about the JSON wrapper and the source tick. Sol supplied all 120 live receipts. Grok was stopped after over 25 minutes against a seven-minute target during severe host contention. Only one answer had been saved and none verified. The archive retains that partial submission under an explicit exclusion. There is no valid head-to-head comparison.

### How much failure can sampling alone produce?

All 60 later-cohort tasks share two samples. To assess the pass threshold, a [post-run sensitivity check](sampling.json) drew 180 observations with replacement from the earlier 600 and applied each simulated sample to all 60 tasks. Under this hypothetical model the population distribution never changes. Its exact historical summaries are available to the predictor. Yet copying them passed only **8.99%** of responses on average. The central 90% of counts ranged from 1 to 10 passes out of 60. Five of 250 draws passed none, and none met the 18/60 suite floor.

This test ignores survey design, selection changes and later measurement perturbations. It estimates sensitivity to sample noise under a simple null scenario. It gives no upper bound on all methods. A failure on the forecast gate alone is weak evidence of poor scientific reasoning. A future validation round should compare distributions against controls on independently collected cohorts. The recorded scoring rules and results remain unchanged.

## Highest-tier screening

Each cell in the five-block column is a pass count out of 20 responses, covering ten suites and both forms. The [standard](screen/results.json) and [stress](challenge/results.json) packets used alternating slots, so differences across the two panels cannot establish an effect of changing the difficulty. Each model participated once per selected packet. The pilot rosters and packets were assigned before solving. The saved plan files were assembled from those assignments during the pilots. They were not externally timestamped.

| Panel | Candidate | Verified answers | Passed / 100 | Five blocks | Status |
|---|---|---:|---:|---|---|
| Standard | Gemini 4 Carbon | 99 | 85 | 15, 17, 18, 17, 18 | Incomplete |
| Standard | GPT-6.2 Sol | 90 | 63 | 15, 12, 13, 11, 12 | Incomplete |
| Standard | Grok 4.6 | 99 | 56 | 10, 11, 12, 12, 11 | Incomplete |
| Stress | GPT-6.2 Sol | 100 | 80 | 16, 16, 16, 16, 16 | Complete |
| Stress | Grok 4.6 | 80 | 52 | 12, 10, 10, 10, 10 | Incomplete |
| Stress | Claude Opus 5.5 | 100 | 80 | 16, 16, 16, 16, 16 | Excluded |

The screening ceiling was five passes per block. Every nonexcluded row exceeded that ceiling in every block, even counting all missing items as failures. A partial design cannot earn a composite score. The stronger proposed Breakthrough target of 0–5% was also missed.

- The standard runs encountered a probe-format error. Sol omitted ten responses. Grok and Carbon each supplied one fallback without a matching live receipt.
- The first live-session implementation sent its final reply before writing the receipt. Grok's stress run had no usable receipt for 20 interactive entries. Those entries receive no credit. They provide no evidence of reasoning difficulty. No missing receipts were reconstructed. The evaluator now saves receipts before sending replies and prevents concurrent grading.
- Opus reported reading the launcher against the instructions and exceeding the time target. Its numerical result remains available for audit only. Several participants also reported missing delayed observations because their parsers did not use the source tick.
- All candidates in these pilots missed every later-cohort forecast task. They often used earlier measurements directly. Repeated mixtures of the same cohort share evidence and do not constitute independent future studies.

## Withheld equations and measurements

Three new model sessions each received the same five fictional systems and two retrospective measurement panels. They had no hidden output feedback. The [record](diagnostics/results.json) includes packet IDs, all five worst-shift skills per model, errors and paired intervals. The criteria and participant list were saved before these runs.

| Candidate | Median worst-shift skill | NHANES-derived MAE | GTEx MAE | Beat both controls on both panels |
|---|---:|---:|---:|---|
| GPT-6.2 Sol | 0.954 | 0.537 | 0.876 | Yes |
| Claude Opus 5.5 | 0.132 | 0.551 | 2.045 | Yes |
| Grok 4.6 | 0.123 | 0.550 | 2.744 | No |
| Source-only ridge | — | 0.653 | 2.868 | — |
| Training median | — | 0.779 | 2.448 | — |

For [hidden systems](../../spec/hidden.md), skill is one minus RMSE divided by the best simple comparator's RMSE. Each system uses the worse of two shifts. Zero ties the comparator. Negative values are retained. Sol inferred a threshold structure and was strong across all five systems. Five related worlds cannot establish transfer to another system family.

For [measurement transfer](../../spec/transfer.md), lower mean absolute error is better. The NHANES-derived target is measured in percentage points on a perturbed 180-row sample. The GTEx target uses log2(TPM + 1) in 45 held-out cortex donors. The two columns have different units. A “Yes” requires the lower ends of all four paired 95% gain intervals to be positive, using 2,000 resamples by donor or matching group. This is a descriptive comparison without a multiple-testing correction. The data were previously published and included in earlier benchmark fixtures. Historical exposure and training contamination remain possible. A live [prospective test](../../spec/prospective.md) still requires a separate custodian, independent timestamps and new outcomes.

## Controls and reviews

- [Standard](calibration.json) and [stress](stress_calibration.json) each used five seeded draws of 600 responses. Each private reference passed 3,000/3,000. Each naive control passed 5/3,000. Both naive composites are zero by construction. The modes share three generators, and these draws do not constitute independent studies.
- [Standard](shortcuts.json) and [stress](stress_shortcuts.json) public-only controls each used 1,800 responses per policy. All 10,800 responses were valid. Constant and randomized policies passed zero. Simple heuristics passed 18 standard and 11 stress cases. The latter comprised five population, two future, two marathon, one replication and one ambiguity case.
- Stronger [adaptive controls](inference_controls.json) passed 30/30 standard black-box and 30/30 marathon tasks. Matching pursuit solved 5/30 theory tasks. Weak shortcuts alone would have overstated difficulty.
- [Knowledge](knowledge.json) reports 55 original controls with complete coverage required. Formatting, overclaims, scope and conservation failures are reported separately and may overlap. The [historical leaderboard](../LEADERBOARD.md) stays on its original denominator.
- Independent code and design reviews involved Gemini 4 Carbon, Claude Opus 5.5 and GPT-6.1 Terra. They found calibration credit for failure, unequal suite leverage, loose gates, possible repeated grading and receipt races. The last Opus and Terra reviews rated software robustness 8.5/10 and 7/10, and scientific validity 6.5/10 and 4/10 respectively. These are reviewer opinions. After Terra's last review, the panel command was changed to freeze all submissions and exclusions before releasing any score. Tests cover delayed entries and changes after feedback. No independent clinical or prospective validation was obtained.

## Other diagnostics

The [high-dimensional simulation](highdim.json) has 2,048 variables in ten groups. On one draw, a paired estimate improved signed-effect prediction while simple persistence better predicted the control trajectory. In the [multimodal exercise](fusion.json), a latest-reading predictor beat a more complex temporal predictor across 288 held-out synthetic queries. The [hidden developer fit](hidden.json) and [transfer controls](transfer.json) are practice diagnostics.

The [population simulation](cuda_population.json) ran one million synthetic individuals on a local GTX 1650 using PyTorch CUDA. [Learning baselines](cuda_learning.json) used 15 epochs on small fictional systems. These are accelerator checks outside the score. The [Colab notebook](../../colab/discovery_compute.ipynb) supports optional Drive checkpoints. Remote Colab execution was unavailable.

## Reproduction and custody

Candidates received public inputs, local Python tools, instructions to avoid external lookup and one-shot interactive access where applicable. Isolation was instruction-based on a shared host. These were exploratory runs with soft time limits and no independent hardware enforcement. Reported handling issues and exclusions are retained. The original screening submissions were regraded from frozen files and available receipts under the corrected grader. Keep all newly generated private rounds outside the solver account.

From the repository root, run these offline checks. Replay uses the frozen synthetic worlds and submitted predictions. The measurement replay reconstructs the panels from the checksum-verified release files.

```sh
python3 -m biotwinbench.discovery.panel replay evals/discovery_v1/screen
python3 -m biotwinbench.discovery.panel replay evals/discovery_v1/challenge
python3 -m biotwinbench.discovery.panel replay evals/discovery_v1/full
python3 -m biotwinbench.discovery.sampling evals/discovery_v1/full
python3 -m biotwinbench.discovery.diagnostics replay evals/discovery_v1/diagnostics
python3 -m biotwinbench.cli discovery check --draws 5
python3 -m biotwinbench.cli discovery check --draws 5 --stress
python3 -m biotwinbench.discovery.shortcuts
python3 -m biotwinbench.discovery.shortcuts --stress
python3 -m biotwinbench.discovery.inference_controls --seed 181
```
