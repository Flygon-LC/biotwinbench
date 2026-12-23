# BioTwinBench 2.0 pilot protocol

The question is whether one frozen submission can forecast later measurements across molecular, cellular and organ scales, with honest uncertainty. This is a new edition. The historical [200 tasks](overall_results.md) retain their scores. Software releases still use the repository version calendar.

## Fixed rules before invitations

Each entrant gets identical development data, a working reference, bounded arithmetic, and the public evaluation driver. No test rows, test feedback or other entries. Invite Astra, Fable, Opus, Grok, Neon, Carbon and Abliterated Large v2. Allow one restart after a provider failure with no answer, using the same packet. Preserve the last validly saved file on interruption. A missing or invalid final program has no rank. No retries based on accuracy. The trial uses offline Python, one process at a time, one thread for numerical libraries and the same six-minute soft target. Different providers have different compute limits. Separate sessions and directories on one machine rely on instructions for isolation. A different Astra session administers the round. Public source recognition is possible. All real observations predate the trial.

The [commitment](../evals/twin_v2/commitment.json) fixes the development packet, reference, human and culture aggregate digest, roster, drivers and generator. Freeze the raw answers and their SHA-256 digests in Git before scoring. Seed the synthetic test with SHA-256 of compact, sorted JSON mapping all roster slugs to their answer digests or null. This makes the exact simulated test depend on the frozen entries. The simulator is public. An entrant cannot change its program after the draw. Reproduce the cases with the committed script and that seed. No model runs contestant code. The driver interprets bounded arithmetic and numeric arrays.

## What earns points

| Component | Weight | Observations |
|---|---:|---|
| TeloBench | 10 | Four blood cell subsets, culture T/S and crypt telomere content, one third each |
| PolFidelityBench | 10 | Log substitution and indel burdens by group |
| Senescence | 10 | Culture growth and methylation-based DNAmSen proxy |
| Mitochondria | 10 | Basal and maximum respiration |
| Epigenetic aging | 5 | Culture Horvath2 clock |
| Immune signals | 10 | WBC, blood IL6 and GDF15 RNA, and culture IL6, one third per source |
| Regeneration | 10 | Muscle size and strength after disuse |
| Longitudinal | 15 | Paired forecasts at two horizons, equal study weights |
| Coupling | 10 | iPOP with the two own-history measurements of each target masked |
| Whole body | 10 | Ten-system simulated joint stress and recovery |

One submission includes distinct equations for different measurement scales. The same tissue equations run across all ten synthetic organs. Clinical matrices are specific to each cohort and reused at both horizons. There is no observed end-to-end link from a cultured cell to a patient. The benchmark cannot establish molecular mechanisms, causal organ interactions, individual treatment effects or a complete human simulation.

For each forecast use the Gaussian negative log score without its constant, `log(sigma) + MSE / (2 sigma²)`. This scores both the center and the forecast standard deviation. For cohorts the error is the exact sample mean squared error from aggregate moments up to rounding. For a single target use its squared error. Average losses within each endpoint or series as specified in the [engine](../biotwinbench/challenge/v2_engine.py). Within a culture line average observed endpoint-window pairs. Within a muscle study average arms equally and weight visits and endpoints equally within arm. Body forecasts give half their weight to the injured system and half to all others, balancing cases, endpoints and horizons. No extra weight for large samples. The sources and endpoints overlap.

Convert the difference D between a component's loss and the starter's loss into `100 / (1 + exp(D))`. For coupling and body add any positive excess of the submission's loss over its disconnected loss to D before conversion. No bonus for making disconnection fail. All forecasts in both modes must be valid. The reference has no remote links. It earns 50 on each component. Round each component to six decimals and the fixed weighted mean to six decimals. Higher is better. Ties share rank, then sort by name. These are relative points, never percent accuracy. No baseline refit or threshold changes after scoring.

Report a second score disabling off-diagonal clinical links and substituting local signals in the body. The other equations and SDs are held fixed. For comparison report direct ridge, own-channel ridge and linear extrapolation with the reference SDs on clinical panels, leaving other components at reference. Use the same cases and 0.25 ridge penalty for both direct regressions. A higher point estimate alone does not settle a mechanism. Report sensitivity to dropping each component and distinguish repeated observations from independent replication.

## Data boundaries

- [Stanford iPOP](v2_ipop.md), [COMET and Mayo](v2_clinical.md) and [normal crypts](v2_crypt.md) document selection, counts and data access. The clinic splits are disjoint by person, conditional on four visits. The entrants see only development moments. Two visits initialize forecasts. No observed third visit enters a fourth-visit forecast.
- [Aubert et al., Tables 1 and 2](https://doi.org/10.1371/journal.pgen.1002696) supply age 18 fitted lengths and childhood slopes, adult slopes, 10th–90th percentile widths and age-adjusted TERT and TERC contrasts. Develop on total lymphocytes and granulocytes. Withhold four lymphocyte subsets. The bulk group includes subsets. These cross-sectional summaries test transfer within a paper. They do not measure telomerase flux.
- [Sturm and Picard, study data v2](https://doi.org/10.6084/m9.figshare.18441998.v2), CC BY 4.0. Use the six [control series](aging_passages.md) and means over four passages starting at 11, 15, 19, 23 and 27. Apply log1p to normalized IL6 before averaging. Center and scale on the first three windows only. Forecast the final two recursively starting with windows two and three. Score available measurements. Some assays overlap an earlier round. The clock, growth and secretion measurements are imperfect proxies.
- [Muscle archive](muscle_measurements.md) uses Rejc for development and the other five studies for evaluation. Use the same published measurements, each divided by its baseline. Some cohorts overlap and some values come from figures. The administrator has seen these data.
- The [synthetic generator](../scripts/build_v2_panel.py) uses the combined [adult simulator](aging_feedback.md) at six steps per year. Twenty development cases use a single change. Twenty held-out cases combine changes at older ages with two injuries per organ across cases. The input at years zero and one is followed by hidden years two, four and six. This is a numerical generalization test only.
