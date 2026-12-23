# BioTwinBench 0.12.22 audit

## Next visit and calibrated physical forecasts

[Protocol and digest](https://github.com/Flygon-LC/biotwinbench/commit/aebfd0c) preceded invitations. [Six raw submissions](https://github.com/Flygon-LC/biotwinbench/commit/8ad41f6) preceded test scoring. Overall retains 90% of the previous nine-test score. The 224-person extension reuses 213 grip outcome measurements from Mobility. The calibrated simulator beat the original by 2.33 points but trailed the refit without simulated drift by 0.12. The separate 55-person grip check lost to persistence. [Results, limits and reproducibility](spec/visit_results.md).

## Previous build 0.12.21

## Individual change and cumulative scores

[Commit f3b764f](https://github.com/Flygon-LC/biotwinbench/commit/f3b764f) fixed the protocol, cohort selection, engine, simulator, packet, roster, Transfer scores and held-out digest before invitations. [Commit 7ac8d0c](https://github.com/Flygon-LC/biotwinbench/commit/7ac8d0c) preserved six policies and the billing-related absence before scoring. The [collection notes](spec/personal_results.md#collection-and-review) cover model overlap, timing and isolation limits. The earlier six scores keep their relative weights. We reserve benchmark 1.0 for the first formal release.

We rebuilt the summaries from the source files, recomputed errors on the same participants and repeated the paired analysis. A separate numerical check using augmented least squares reproduced all 294 endpoint errors across entries, controls and refits, the component scores and Overall. The workbook differs slightly from the paper on the number of records and mean changes. The [results](spec/personal_results.md) explain the age filter and report both sources. Only aggregate data and the submitted policies are published.

Neon led the cumulative score. Fable passed both refit checks. After viewing results we added an unranked [linear comparison](evals/personal/linear.json) to test whether Fable's gain on Physical required the nonlinear projections. The linear approximation recovered almost all of it. A separate Opus 5.6 review identified how strongly Fable penalized grip history. We repeated the reduced fit with lighter penalties and recovered 97% of the Physical gain. We also checked a regression using only the most recent reading. These post-scoring checks and the separate external grip comparison have no effect on ranks. Opus also entered in another session. The review caught a stale asset version in a site test and a source-only script in the installed-wheel CI step. Both were corrected.

## BioTwinBench 3.0 transfer

[Commit e9b6dd0](https://github.com/Flygon-LC/biotwinbench/commit/e9b6dd0) fixed the protocol, data builders, engine, packet, reference, roster and test digest before invitations. [Commit 3a28bb5](https://github.com/Flygon-LC/biotwinbench/commit/3a28bb5) recorded six submissions before scoring. The provider declined Abliterated Large v2 for billing. Sessions were separate by instruction. The administrator and first-ranked entrant were different sessions of GPT-6.3 Astra. Public sources could have been familiar.

We rebuilt the aggregate moments from the source files and reproduced each entrant’s scores by iterating the equations directly on individual records. Both molecular tests weight the same six test donors equally. No individual records enter the archive. The main replay uses compensated weighted sums to match the collection runtime across Python versions. Python 3.11’s ordinary summation had changed the final decimal in two disconnected diagnostics. The locked engine and rankings stayed unchanged.

[Joint ridge led all six entries](spec/transfer_results.md). The top two entrants were separated by 0.054 points, with a paired range across zero. The prespecified connection check failed for all six. We added supplementary pairwise Overall ranges for all entrants. The main replay verifies the digest of the paired file, and recomputing it requires the original study files.

A separate Claude Opus 5.6 session reproduced the submitted scores and approved with notes. That model also ranked fourth. We clarified that the comparison with local ridge concerns full-history forecasts, updated the registry version and corrected links to the separate Open Aging Bench submission form. Packaging checks also identified local proposal drafts in a test source archive. We excluded that directory and verified the rebuilt archives before publishing.

## BioTwinBench 2.1 linked follow-up

[Commit f88d741](https://github.com/Flygon-LC/biotwinbench/commit/f88d741) fixed the [protocol](spec/linked_plan.md), source loaders, estimator and scoring before invitations. [Commit e8a3cb7](https://github.com/Flygon-LC/biotwinbench/commit/e8a3cb7) added a separate split sensitivity check after invitations. [Commit 8039896](https://github.com/Flygon-LC/biotwinbench/commit/8039896) froze six submissions before deriving the folds. The seventh provider declined the request for billing reasons. The time limit was a soft target. Some runs took longer. Sessions relied on instructions for isolation. Opus reported that project notes had loaded automatically. A separate Astra session administered the trial.

[Five public studies](spec/linked_results.md) yielded 1,388 eligible participant records. We checked source digests, reconstructed the folds and checked aggregate scoring against participant-level squared errors. The archive excludes raw rows and participant IDs. Exposure to public data before the trial cannot be excluded.

Astra led Overall with 53.362 and Follow-up with 50.215. None of the six entrants benefited from the extra inputs in the official split. Every entrant’s paired range included zero. Astra led Follow-up in 19 of 20 alternate partitions but gained from the extra inputs in 13. The other entrants gained in zero to eight partitions each. The alternate partitions and paired analysis have no effect on rank.

A separate Opus session approved with notes. Opus also ranked second in this trial. We clarified the narrow Follow-up spread and results across splits. An invalid policy on a held-out fold now leaves the other policies ranked. File integrity errors still stop replay. No archived scores changed.

## BioTwinBench 2.0 pilot

[Commit 2dcea33](https://github.com/Flygon-LC/biotwinbench/commit/2dcea33) locked the [protocol](spec/twin_v2_plan.md), inputs, roster, reference, forecast engine, simulator and aggregate observation digest before invitations. The team had access to published measurements, including older crypt donor means, during task design. Rebuilding from the pinned source files, transcribed blood table and archived muscle summaries reproduced the observations and public packet byte for byte. Source checks verify the pinned inputs, not independent transcription from every paper.

[Commit 9867d4a](https://github.com/Flygon-LC/biotwinbench/commit/9867d4a) froze six unedited submissions and [disclosures](evals/twin_v2/manifest.json) before grading and drawing the synthetic test. The seven invitation directories had identical input files. Abliterated Large v2 had a provider billing failure and received no rank. Separate sessions used the same host with instruction-based isolation and a soft time target. Entrants recognized the public studies. Two reported remembering approximate mutation rates. An Astra session administered the comparison and a separate Astra session entered it.

Replaying the [results](spec/twin_v2.md) and regenerating both synthetic samples succeeded on Python 3.11–3.14. The installed wheel also replayed the archive. A separate calculation from the reported losses reproduced the weighted scores, ranks and component omissions. Direct forecasts on 124 held-out people matched the aggregate clinical checks within 1e-8. Only aggregate data leave the participant-level checker. The paired resampling and common-uncertainty results are supplementary. Neither changes official scores.

Astra led with 56.51, falling to 52.87 after omitting the simulation and rescaling. No entry beat the fixed forecast on either molecular component. All six used identical mutation-count equations. The [original 200 tasks](evals/overall/LEADERBOARD.md) still replay unchanged.

A separate Claude Opus 5.6 session reviewed the data flow, scoring, clinical checks and leaderboard and approved with notes. Its model also placed second. We checked the body equations and the loss differences, and clarified the penalty for links that hurt forecasts, Astra’s use of local signals only in the simulation, and the fixed uncertainty assigned to controls. Rankings stayed unchanged.

# BioTwinBench 0.12.17 audit

## Overall coverage

[Commit 36b331a](https://github.com/Flygon-LC/biotwinbench/commit/36b331a) fixed the 200-task denominator, pass weighting, roster and [common instructions](evals/overall/INSTRUCTIONS.md) before invitations. The public prompts and data match all 260 files from 0.12.2. Regenerating the 18 packets from the current suites gave identical bytes. The fixed set excludes the later 24-task developmental extension. The grading code includes the 0.12.3 changes to negation handling. Replaying the historical Grok 4.6 answers reproduced 156/200 overall, including 25/35 on TeloBench and 27/35 on PolFidelityBench.

[Commit b91a7e2](https://github.com/Flygon-LC/biotwinbench/commit/b91a7e2) froze 101 submission files and their digests before grading. Four models attempted all 200 tasks. Carbon saved 137 answers and Abliterated saved 167. Opus returned none. Fable and Astra tied at 173/200. A second aggregation with the existing leaderboard command reproduced all 126 model and suite counts. Replaying the archive on Python 3.11 through 3.14 and from an installed wheel reproduced the reports. Removing a conflicting telomere prompt and a trajectory item with a revealing hint [left the order unchanged](spec/overall_results.md).

The [five aging experiments](https://labs.flygonlc.com/aging/bench#aging-experiments) remain separate. Changing their display units does not add tasks to Overall.

An Opus 5.6 review of the scorer, site and longitudinal analysis approved the changes with notes. It used test fixtures and did not inspect the final submissions. A separate Opus entry was declined by its provider. The review identified clicks lost during document transitions, an interrupted transition error, mobile page overflow and inconsistent disclosure length limits. Sorting and tab selection now update immediately with element fades. The rapid-click check passed at 360 and 1280 pixels. The scorer and site accept at most 1,500 UTF-16 code units for each note.

## Lung function in the same participants

[Commit 2992789](https://github.com/Flygon-LC/biotwinbench/commit/2992789) set the within-person change targets, six baseline genes, controls, penalty, exclusions and decision rule after inspecting metadata and before scoring. The [results](spec/lung_change.md) reproduced from the public series matrix and platform table. Among 59 people followed for 12 months, adding blood RNA increased root mean squared error for both outcomes. The paired resampling range for the change in gas transfer error included zero. A second least-squares implementation reproduced all 54 reported prediction metrics and 12 percentile limits. Only aggregate results are archived. No leaderboard points depend on this cohort.

# BioTwinBench 0.12.16 audit

## Organ function across survey cycles

[Commit 5463d27](https://github.com/Flygon-LC/biotwinbench/commit/5463d27) locked the six NHANES panels, source hashes, public packet, scoring code, controls and held-out digest before invitations. [Commit 9f7b7da](https://github.com/Flygon-LC/biotwinbench/commit/9f7b7da) froze all seven submissions before grading. The public files were accessible to the operator. A separate Astra session competed and ranked first. Opus used the allowed provider retry. The [results](spec/function_results.md) describe prior knowledge and the limits of the shared machine.

All 38 input files matched the pinned hashes. Rebuilding reproduced the six sets of aggregate statistics. Direct errors from participant rows matched all archived RMSE and R² values within 10⁻⁸. The leader held across 91 masked survey unit omissions. The top five were within 0.12 points and the simple blood control was 0.13 behind first. Those overlapping omissions cannot establish the ranking in new samples. Removing both types of interaction improved every entrant’s score. The simulator remains unchanged. The [lung RNA comparison](spec/lung_transfer.md) was fixed locally and earns no points. The original four GEO files reproduced the archived results.

An independent Opus session reconstructed all eleven scores within 6 × 10⁻¹⁴ points. Opus also entered the round. Review prompted a clearer warning about the small margins and a fix to the way the site labels cached results.

---

# BioTwinBench 0.12.15 audit

## Human muscle recovery and molecular checks

[Protocol c880869](https://github.com/Flygon-LC/biotwinbench/commit/c880869) fixes the test digest and comparison. [Controls 680118f](https://github.com/Flygon-LC/biotwinbench/commit/680118f) and [seven programs a699fa2](https://github.com/Flygon-LC/biotwinbench/commit/a699fa2) precede test scoring. Each program ran on the same 9 groups and 13 visits across five published studies. Independent calculation from the exported predictions reproduced native errors, all 338 interval scores using three quantile losses, coverage, study omissions and ranks. The Lim workbook reproduced both group summaries. The original study notes document the Suetta input discrepancy and readings from plots.

Astra led at 3.3674. A separate Astra session administered this round. Several models recalled some of the five test studies. The exponential control beat all entrants after excluding Suetta and Vigelsø together. This also held after excluding Franchi, whose Methods identify the earlier Sarto data recalled by Carbon. These are [retrospective results](spec/muscle_results.md). The new muscle response did not beat the exponential control on either point error and remains opt-in. The [molecular comparison](spec/aging_molecular.md) adds checks outside the leaderboard for blood cell subsets, telomerase activity and mutation classes. No earlier results changed.

A separate Opus session reconstructed the entrants’ predictions, checked the archived controls and independently verified coverage, omissions and ranks. Opus also competed. The review prompted fuller disclosure of recalled values, the single-study reversal and a rounding correction. Secondary comparisons use fixed control widths and remove overlapping studies without changing the official scores.

---

# BioTwinBench 0.12.14 audit

## Human fibroblast predictions

[Protocol 861d4fb](https://github.com/Flygon-LC/biotwinbench/commit/861d4fb) locked the measurement code, source selection, arithmetic and rules. [Submission lock c7cd313](https://github.com/Flygon-LC/biotwinbench/commit/c7cd313) contains all seven original programs. The first eligible [public draw](https://api.drand.sh/public/6751440) set the later tile selection. The raw source data are public. New spatial summaries are the only targets created after submission.

We independently recalculated all 111 image summaries on both tile halves, including alignment from the two eigenvalues of each patch tensor. We checked the weighted score via three quantile losses against the CSV, the selected image features and exported forecasts. The 103 comparisons per program, frozen runs, repeated samples, controls, line wins and ranks reconciled. Offline replay passed on Python 3.11 through 3.14. The site accepted the real archive and retained access to earlier rounds. A separate Opus session reproduced the ranking and timing. It also flagged sensitivity to line E and a retry delay after partial downloads. Opus also competed in this round.

**GPT-6.3 Astra scored 0.4836 overall, against 0.5681 for persistence. Lower is better.** Claude Fable 5.2 led on the newly measured images. Claude Opus 5.6 led on the complementary tiles from those same images. Only Grok 4.7 beat persistence on relative telomere length. A linear trend beat every model on cell diameter. These results test prediction in culture and cannot establish that a model reproduces the underlying mechanisms of aging.

---

# BioTwinBench 0.12.13 audit

## Executable simulation of adult aging

[Commit 2043374](https://github.com/Flygon-LC/biotwinbench/commit/2043374) locked the inputs, framework, thresholds, invited models, controls and observation digest before collection. We rebuilt all 75 comparisons from the transcribed summaries and existing fixtures and reproduced the digest. The six submitted programs passed the numerical and sensitivity gates. We reran each program from its original JSON, reconciled its error and coverage counts with the exported projections and checked the site's ranking against the local archive.

**Opus passed three of six tests. The other five submitted simulators passed two each.** All six passed telomere length and mutation accumulation. Opus also passed grip strength. No entry passed tissue RNA, arterial stiffness or volume recovery. Abliterated returned no program in two attempts. First-place Opus reported tuning its equations to values it remembered from published studies, possibly including the target studies. Fable also used remembered values. These retrospective results can reward recall.

A separate Opus session reviewed the leaderboard and independently reproduced the errors, coverage and ranks. The reviewer was the same model as the winning entrant. We made the recall disclosure prominent and added the comparison with the simple control. Holding cell fractions at age-20 levels reduced arterial error for five of the six entrants.

The [analysis](spec/aging_simulation.md) separates the locked tests from a later sensitivity check that freezes cell fractions. A regression test also demonstrates different molecular rates that give the same measured outputs. The same model family administered the pilot and submitted the Astra entry in a separate context. The public results disclose shared-host isolation, unequal compute and the possibility of prior knowledge. All three historical Recovery rounds retain their existing scores.

---

# BioTwinBench 0.12.12 audit

## Tissue recovery and senescence

We recorded a [retrospective plan](spec/aging_longitudinal_plan.md) after seeing published summaries and before comparing the frozen dynamics. Of 24 follow-up measurements across muscle and liver we reserved two to set a simple time constant per tissue. The [remaining 22](spec/aging_longitudinal.md) are scored separately by study with the extra intervention kept apart. Early MRI and CT recovery exceeded model predictions. Fibre-area changes were mixed. Structural changes can differ from changes in functional sites.

Separate cumulative balances track arrest, removal and replacement. Both simulation modes reproduced the direction of the older-versus-younger muscle marker comparison. A post hoc check with no injury also did so. Net changes cannot establish a clearance rate. Halving the day step shifted recovery by less than 0.000001 points. The original aging, organ validation, RNA and feedback reports replayed byte for byte.

Fable independently checked the muscle and Everson tables against published summaries. We clarified visit denominators, uncertainty, source links and the interpretation of liver staining. Opus approved the implementation with notes before the new scores were available. We narrowed the timing claim and required the public page to reconcile mechanism counts against each archived case group.

## Synthetic recovery

The [third round](spec/aging_recovery_v3.md) adds an unchanged setting and records two years of responses. Adding the autophagy index distinguished impaired autophagy from the default in all 20 [separate matched probes](evals/aging_serial_probe.json). The two sets of injured-minus-peer differences alone were identical after rounding in 16 of those pairs.

All seven entrants returned valid answers. We regenerated 196 trajectories, independently recomputed the 196 model predictions’ scores and checked the 10 organ omissions against the [published results](evals/aging_recovery_v3/LEADERBOARD.md). Astra scored 98.58, Neon 98.28 and Opus 98.16. Astra also administered this internal pilot in a separate session. Compute was unequal. All four unchanged cases were older than the training maximum of 73. The third-round archive and site disclose the imbalance. Finer integration left the rank order intact.

---

# BioTwinBench 0.12.11 audit

## Aging dynamics and independent measurements

We [specified two local feedback equations](spec/aging_feedback_plan.md) before extracting the blood telomere outcomes. The combined simulation tracks 202 variables across the adult body and ten tissue systems. In the [paired injury experiment](evals/aging_feedback_pairs.json), it closed less of the five-year functional deficit in every system at age 80. The mean fell from 88.13% to 83.20%. Mean persistent excess rose from 0.336 to 0.587 percentage points. These are consequences of synthetic equations.

The [blood comparison](spec/aging_telomeres.md) covers 7,240 observations in separate NHANES cycles. All five primary regression fits undershoot every held-out decade, making their mean absolute errors identical at 0.04347. Each of 57 survey unit omissions retains that tie. The apparent gain for older adults reverses when the survey roles swap. Previously seen RNA, staining and organ comparisons also fail to show a consistent improvement. The experimental equations remain optional. See the [full results](spec/aging_feedback.md) and [reproducible report](evals/aging_feedback.json).

## Recovery leaderboard

The [second pilot](spec/aging_recovery_v2.md) uses a fresh packet, the combined dynamics and masked year-one responses. The [commitment](evals/aging_recovery_v2/commitment.json) records both digests, instructions and the model panel before testing. The operator kept the answer key and seed off the shared filesystem during collection. Folder boundaries and compute limits relied on participant compliance. The original archive remains unchanged and available by explicit path.

All seven models returned 24 valid predictions each. [GPT-6.3 Astra scored 94.00, Claude Opus 5.6 scored 93.67 and Gemini 4 Neon scored 93.52](evals/aging_recovery_v2/LEADERBOARD.md). Opus led when the musculoskeletal cases were omitted. Astra also administered the round in a separate session. Opus reported multiple threads in an exploratory run. This pilot ranks answer accuracy under unequal compute.

We regenerated the packet and key, independently checked all 168 predictions and verified the site summaries against the archive. Opus reviewed the implementation before scoring. We checked its documentation notes against the final protocol and age counts. An [additional probe](spec/aging_recovery_v2.md#can-the-measurements-distinguish-impaired-autophagy-from-no-change) found that the rounded year-one response to impaired autophagy matched the unchanged control in 19 of 20 simulated pairs. Correct mechanism labels can reflect elimination.

---

# BioTwinBench 0.12.10 audit

## Tissue-specific aging signals

We recorded the [evaluation plan](spec/aging_rna_plan.md) before extracting the expression outcomes. The [GTEx comparison](spec/aging_rna.md) uses 3,363 donor–tissue observations from eight systems. Fitting and test donors are disjoint. Brain and kidney cortex lack sufficient coverage. The importer publishes aggregate moments only.

For CDKN2A, tissue calibration reduced held-out mean absolute error from 0.16375 to 0.09396. For CDKN1A it reduced error from 0.29106 to 0.26557. The direction held for both genes after exchanging donor halves and across all single-tissue omissions. A tissue-specific linear age control was competitive on both genes. In [2,000 donor resamples](evals/aging_rna_sampling.json) the central 95% of error differences against linear age spans zero for both genes. Against the shared slope, the CDKN1A range also spans zero (−0.03903 to +0.01141). The CDKN2A range stays below zero (−0.07595 to −0.04504).

The calibrated readout failed to transfer to p16 staining. The [score archive](evals/aging_rna.json) retains all three disagreements with the Park et al. ordering, along with the small-sample and cross-assay caveats. We left the underlying aging dynamics and the earlier recovery contest unchanged.

---

# BioTwinBench 0.12.9 audit

## Checks against human measurements

The [human measurements report](evals/aging_validation.json) keeps the seven age profiles separate. Starting from matched developmental reserves, the coupled simulator has lower mean absolute error than the earlier body model for six profiles across all ten paired runs. It has higher error for female kidney filtration. A constant curve beats both models for hemoglobin in both groups. The [organ comparison](spec/aging_organs.md) gives the original measurements, transformations and reference groups. These are cross-sectional comparisons of shape, with no parameter fitting.

A straight line in age gives the same ordering as the simulator on [tissue marker changes](spec/aging_markers.md). Reassigning simulated tissues while keeping the human donor age bands fixed does at least as well in 4,032 of 5,040 assignments for p16 and 99 of 120 for p21. The current marker comparisons cannot distinguish tissue-specific aging from this age effect.

## Synthetic recovery

The [aging recovery leaderboard](evals/aging_recovery/LEADERBOARD.md) uses a single shared packet with 60 labeled cases and 24 test cases. Each case compares matched injured and uninjured runs. The [protocol](spec/aging_recovery.md) gives the error scales, six hidden changes and two controls. The results separate mechanism identification from the errors in functional recovery and persistent senescence. These are synthetic outcomes. Scores provide no evidence of clinical validity.

The replay checks the archived inputs and raw submissions, recomputes every score and tests whether omitting one organ changes the lead. Optional regeneration recreates the packet and answer key from 168 simulations. The older [leaderboard](evals/LEADERBOARD.md) retains its original grading scale.

---

# BioTwinBench 0.12.8 audit

## What the simulator can distinguish

[Cellular aging](spec/aging.md) now separates senescent site removal from tissue renewal in ten coupled systems. In the [paired comparison](evals/aging.json), the two faster-clearance runs reach similar persistent fractions at 80. The run with limited renewal has fewer functional sites and more vacancies. Each comparison uses the same developmental draw. The clearance multiplier has no treatment costs. This is a result of synthetic rate equations.

The age-only control reproduces every eligible human marker direction. The [measurement notes](spec/aging_evidence.md) retain skipped contrasts, conflicting observations and mismatches in early adult grip strength and filtration. No marker result counts toward an audit pass.

## Software checks

All seven audit checks pass. The largest absolute tissue change when doubling time resolution is below 0.000001 for a renal injury at 80. A separate 40-run stress test reached age 115 on both developmental arms at six steps per year. It covered all twelve scenarios and sixteen complete local injuries at the extremes of the multiplier range. Maximum site-balance error was below 4 × 10⁻¹⁵. All eight older body protocols kept identical output digests.

Fable checked conservation and identified reduced convergence order near piecewise thresholds. Grok tested injuries in all ten systems and found weak remote effects and thresholded outputs. Carbon checked the clearance and renewal comparison on both arms for ten seeds, plus the age-only control. Abliterated reproduced the recovery arithmetic and the normalized organ profiles. Neon found that combined scenarios could open on the wrong run and that settings after the final age could silently do nothing. The corrections include explicit event checks, a selectable reference, a matched injury-only reference for combined runs, and numerical checks for organ outputs. These software checks offer no independent evidence of human efficacy.

The initial Opus review found that temporary injury could slow the underlying loss of organ structure. With the original equations, some injured organs eventually overtook their uninjured peers. The correction uses the stored reserve for proportional loss and effective function for the signals that set the loss rate. A new regression test compares each of ten injured organs to its uninjured peer at every birthday from 50 to 100. The published audit was regenerated after the correction.

All 28 aging tests passed on Python 3.11, 3.12, 3.13 and 3.14. The Python 3.14 suite covered 383 tests with four optional skips. The installed Python 3.11 wheel reproduced the complete audit byte for byte. The packaged explorer was exercised offline in Chromium at widths of 320, 390 and 1,190 pixels.

## Sensitivity to the developmental draw

After the correction we repeated the four clearance and renewal scenarios through age 80 for seeds 0–8 and 42, each on both developmental arms. At the faster clearance setting, limiting renewal lowered the functional share by 3.12 to 4.00 percentage points across these 20 paired comparisons. The persistent share changed by less than 0.003 percentage points. This range describes sensitivity to starting conditions within one set of equations. It provides no uncertainty estimate for humans.

```python
from statistics import fmean
from biotwinbench.simulators.aging import simulate

for seed in [*range(9), 42]:
    for arm in ("original", "reciprocal"):
        pair = [
            simulate(name, seed=seed, arm=arm, end_age=80)["trajectory"]
            for name in ("faster_clearance", "faster_clearance_limited_renewal")
        ]
        assert pair[0][:30] == pair[1][:30]
        for field in ("functional", "persistent"):
            usual, limited = [
                fmean(t[field] for t in run[-1]["tissues"].values()) for run in pair
            ]
            print(seed, arm, field, 100 * (limited - usual))
```

---

# BioTwinBench 0.12.7 audit

## Forecast comparisons

In the [2020–2024 comparison](spec/population.md), the guarded trend reduced mean absolute error from 1.399 to 1.166 percentage points relative to the earlier flat allocation. The rule won three years and matched that baseline twice. Applying the linked simulator to the same five-year totals gave 1.219 points. Choosing the method with the results already known limits what this test shows.

After fixing the rule, we filled the two missing years in the [national series](spec/period_tables.md) and checked 2018 and 2019. The trend scored 0.301 points against 0.535 for the flat baseline and 0.309 for repeating the latest table. The linked version scored 0.274. These two public targets also appear in the inputs for later forecasts. The [frozen 2027 curves](evals/population_2027.json) have a fixed scoring plan and no observed grade.

## Inquiry 5

A contestant has to identify every transition of an unknown device and propose six tests that would detect every single wrong destination. On the [50 calibration devices](evals/inquiry_calibration.json), the reference passed all 50. No deliberate negative control passed in 300 attempts. With the right model and forecasts, uniform random test sequences passed on 6 devices. The [pilot](evals/PROCEDURAL.md#hidden-device-pilot) measures model performance separately.

## Independent review and follow-up

Claude Opus 5.6 approved the reviewed snapshot with notes and rated it 9/10. It independently reproduced the forecast arithmetic and identified two devices where the reference learner ran out of horizon or budget. The revised learner searches confirmed transitions for shorter routes and prioritizes rarely tested paths. Both cases now have regression tests. On a follow-up sweep of seeds `rev-0` through `rev-6755`, the revised learner recovered all 6,756 devices and traversed every transition in at most 110 runs per device. This sweep checked state recovery and active coverage only. The review also prompted a fixed digest for the archived 2027 curves.

The review covered the five-year forecast, 2027 predictions, original device protocol and reference implementation. The earlier-year comparison, random-design comparison, format checker, pilot clarifications, efficiency counts and subsequent fixes received local checks separately. The historical suites, leaderboards and prior Inquiry grades are unchanged.

---

# BioTwinBench 0.12.6 audit

## Population forecasts

The [retrospective comparison](spec/population.md) covers ages 21–100 in 2020–2024, conditional on reaching age 20. Each forecast uses only tables published before its target year. We knew the outcomes when choosing the method. Mean absolute error was 2.319 percentage points for the latest table, 1.454 for the linked forecast and 1.399 for evenly distributed risk. The simpler method also won when both used 2019 as the sole reference for 2023. The results support pooling historical data but leave the benefit of the simulated age profile unproven.

## Noisy Inquiry

[Reference solvers](evals/inquiry_calibration.json) using the public interface passed all 200 episodes across four versions. None of 1,150 negative controls passed. In the [shared-host pilots](evals/PROCEDURAL.md#noisy-inquiry-pilots), contestants passed 20 of 20 submitted Inquiry 3 episodes and 10 of 12 Inquiry 4 episodes. Four planned Inquiry 3 episodes had no submission following provider failures. Both pass rates exceed the exploratory 25% ceiling. Changes to the panel and seeds limit comparisons between pilots.

## Independent review

Claude Opus 5.6 approved with notes and rated the work 8.5/10. We added the even allocation comparison for the 2019 reference, disclosed hindsight in the machine-readable report, documented the change from Inquiry 2 to Inquiry 4 as the default, and linked the pilot records. A new regression test isolates the falsification check by submitting experiments that meet the other requirements but cannot distinguish competing explanations.

---

# BioTwinBench 0.12.3 audit

The current fixed collection has 19 suites and 224 tasks. The previous 200-task leaderboard and all procedural pilot results remain separate. All 224 reference answers pass. Neither the naive nor the adversarial submissions passed any fixed task. The automated audit returned zero high or medium findings.

## Linked simulation and Inquiry

The [population comparison](spec/life_course.md) covers normalized prenatal shape, age-specific reference stature and survival. The survival adjustment uses only the 2019 U.S. period table and unlinked simulation to derive its factors. The 2023 comparison was visible during development. Neither linked arm beat the unchanged 2019 table on any of 32 paired draws.

The [Inquiry pilots](evals/PROCEDURAL.md#inquiry-pilots) motivated a second test with three independent delays, a threshold search, and predictions on new tests designed to distinguish nearby alternatives. Across 50 draws for each version, [public-input reference solvers](evals/inquiry_calibration.json) passed 100/100 and negative controls passed 0/450. These controls do not measure model difficulty. Replay verifies the original packet IDs, transcript inventories, hashes and individual responses.

### Independent review

Claude Opus 5.6 approved the simulator and Inquiry implementation with notes, rating it 8.8/10. The reviewer reproduced duplicate draws across zero because the pseudorandom generator treats opposite integer seeds alike. The linked simulator now rejects negative seeds, including in paired sensitivity analyses. We also documented accepted-action replay and fixed the default protocol for the standalone adult engine. The reviewer ran eight adult protocols and reported 400 additional successful reference episodes on the first track and 130 on the second. These solver checks are separate from the model pilots.

## OntogenyBench

The cross-review selected one L5 suite with 24 separately solvable tasks. The implementation adds 485 numeric outputs, 394 submitted-operand checks and six development protocols. The registry and Python validator accept `implemented_v0.5`. The Flygon Labs integration test checks that registering OntogenyBench leaves the historical task denominator intact.

- **Numerics.** A relay gain of 1.29 and source of 0.633 move the nearest relay site 0.19533 away from the threshold. The segmentation clock uses an initial slope of 0.0614 radians per site. The smallest sampled threshold distance is 0.001266 in task 03. A separate task 15 gate rejects observations within two ticks of any closure, including after step halving. Step halving retains the observation grid, all discrete outputs and a tenfold error allowance. Linear and ratio checks propagate input rounding, including the denominator in the conditional birth mean. Six-decimal task 24 and perturbed task 22 submissions pass. Task 11 accepts a tie probability down to −1e-10, consistent with its rounding tolerance.
- **Closure regression.** In task 15, the new stiffness draw changes 17 of 18 answers. Observations at ticks 95 and 187 are at least four ticks from any central closure and three from any shifted closure. The build rejects a shortcut that reproduces either arm. Mean stiffness misses 11 keys, constant stiffness 1.4 misses 17 and treating file order as site order misses 12.
- **Leakage.** A separate standard-library solver recomputes all keys with reversed rows in the exported packet. The auditor checks every numeric protocol result against every target and tests input copying, equilibrium or plateau substitutions and additive extrapolation with passing scope and rationale. Matched arms reuse only the specified inputs.
- **Calibration.** For 05, 06, 11, 18, 23 and 24, each oracle passed 50/50 whole tasks and each shortcut passed 0/50. The [manifest](benchmarks/ontogenybench/data/PROVENANCE.json) records empirical rates, diagnostics and the independently matched XML and PDF transcriptions of [WHO Table 11](https://doi.org/10.1371/journal.pmed.1002220.t011).
- **Release checks.** All 224 fixed gold submissions pass. OntogenyBench scores exactly 1.000 on all 24. No adversarial or naive submission passes. Audit high and medium counts are both zero. The suite verifier covers six worked cases and all six protocol ledgers have tests at relative tolerance 1e-8.
- **Open evaluation.** The 7 Control and 17 Frontier tasks include ten nominations retained at Frontier after the pilot. Report refusals separately. All historical run metadata files specify `benchmark_version` 0.12.2 and include `ontogenybench` in `excluded_suites`. The JSON and Markdown leaderboards for 18 suites and 200 tasks regenerate byte for byte. A solver replay is a correctness test and provides no model difficulty estimate.

---

## Procedural challenge evaluation

The [calibration report](evals/challenge_calibration.json) covers 39 one-shot tasks on 50 predetermined draws. Reference solvers passed 1,950/1,950. The 35 synthetic tasks have nine shortcut probes each. The four observed exercises have one structural probe each. Zero of the 15,950 shortcut attempts passed. The three interactive experiments and private aggregate importer have separate tests. The importer was tested on synthetic fixtures only.

The [pilots](evals/PROCEDURAL.md) exceeded the 25% ceiling on the inverse, discovery, reconstruction, multiplex and pulse timing tracks. No promotion follows from shortcut failures. A discovery contestant reported private plan access. Its saved score is flagged and excluded from blind evidence. Plans and submissions from these pilots are for replay only. Use new private draws under enforced isolation for future evaluations.

The [multiplex forecasts](spec/multiplex.md) passed all 200 public-input recovery checks. Independent tests enumerate small examples of all four history laws. The [pulse timing estimator](spec/pulses.md) also reproduced all 200 cases. It has a model-class advantage and checks its fit on 20 public validation records per task.

Independent review exposed a case where two of three multiplex groups had equal trace labels and reconstruction returned incorrect operators. Recovery now rejects ambiguous labels. The generator checks detector invertibility, limits candidate retries for multiplex and `link_b1`, and checks the mosaic forecast against a tighter numerical tolerance. Across all 50 calibration seeds, the combined reconstruction and multiplex packet IDs and grading keys matched their pre-fix versions exactly.

The panel validates private seed format, preflights all packets before export, and records invalid or excluded submissions without editing them. Each new or changed high-tier prompt must match a calibrated generator under the release tests. The archived leaderboard regenerates unchanged.

---

## Experimental challenge evaluation

The [first two experimental pilots](evals/PROCEDURAL.md#experimental-assay-pilots) both exceeded the 25% per-draw limit. The pilot archives preserve the old packets, private rubrics, submissions and reports. Their checksums are verified by [the replay script](scripts/replay_biophysics_pilot.py). The first pilot predates full rubric commitments. Supplementary attempts are identified separately.

The second version added checks for centered contact counts, local sampling density and base composition. It removed assay descriptions and identifying group names, excluded non-substitutions from regulatory tasks and committed all grading fields in the operator plan. Input files have pinned SHA-256 values and the package includes the source notice. The new grading CLI is exercised from an installed wheel.

The [third pilot](evals/biophysics_v3_pilot/results.json) stayed within the per-draw limit for Astra, Grok and Fable. Its highest score was 2/12. The previous Astra solver separately reached 3/12. The third version adds nine spacing controls per single-substitution task. All 600 known-label submissions passed the [calibration](evals/biophysics_calibration.json), and none of the 11,200 named controls passed. The experimental tasks draw from a fixed, public source pool. Repeated variants, memorized sequences and cross-draw dependencies limit interpretation. These checks do not establish the attainable accuracy of a packet-only predictor.

---

# BioTwinBench v0.4 — Multi-Round Adversarial Audit & Hardening Log

**Benchmark:** BioTwinBench v0.4.0 (7 Layers, 9 Executable Suites, 138 Deterministic Tasks: 24 Apex + 21 Extreme + 38 Frontier + 55 Control; All 10/10 Human Organ Systems Live)  
**Audit Date:** December 21, 2026  
**Audit Principle:** Every major release underwent **multiple independent adversarial judge-and-improve cycles** (`GPT-6.3 Astra`, `Grok 4.7`) running zero-edit empirical exploit scripts with strict zero author overlap, followed by full blind red-teaming across frontier model families (`GPT-6.2 Sol`, `Gemini 4 Carbon`, `Grok 4.6`, `Abliterated GLM-5.3`).

---

## Executive Summary

| Round | Independent Judge | Blind Red-Team Models | Verdict Before Fixes | Key Classes of Bugs Found & Eliminated |
|---:|---|---|---|---|
| **Round 1** | `GPT-6.3 Astra` (`codex`) | `Gemini 4 Carbon` (32/34), `Grok 4.6` (23/34) | `HOLD` | All 6 variant/gene panels had passing shortcuts (gene prevalence `POLG` 0.945, `cv_o3` position-reset concat 1.000, `epi_e1` raw median 62.66 yr MAE, AA composition heuristics); grader empty-rationale & keyword bypasses; `telo_r3` fabricated cheetah row; reversed MiDAS AMPK polarity (`Wiley 2016`); `cv_o7` Windkessel estimand (`R+Z_c`); `hard_h1` coordinate off-by-1; `coupling_c7` finite-time vs analytical saddle-node; `mito_r2` conservation residual 5.43. |
| **Round 2** | `Grok 4.7` (`cursor_personal`) | `GPT-6.2 Sol` (27/39 Frontier), `Gemini 4 Carbon` Closed-Book (20/24 No-Code) | `CHANGES_REQUESTED` | Verified 0/4 simple non-bio ClinVar shortcuts passed, but caught: `cv_o5` gold rounding (`-1.3e-7`) failing exact OLS (`-1.27141e-7`) under `abs_tol=1e-10`; `hard_h1` plain-language `functional_assay_note` giveaway; `sen_r2` 3 duplicate genes (`LOX`, `MME`, `CTH`); `pol_r1` `n=2` POLD1 group; `telo_r3` missing Audouin's gull (`Larus` vs `Ichthyaetus` synonym); `coupling_c7` 6× repeated invariant; `grader.py` nested/extra-field overclaims & `"not without"` / `"cannot deny"` false-negation leaks; Flygon `/aging/bench` dropping `frontier_pass_rate` / `macro_layer_pass_rate` & `robots.txt` blocking `/api/biotwinbench`. |
| **Round 3** | `GPT-6.3 Astra` (`codex`) | `Gemini 4 Carbon` B1+B2, `GPT-6.2 Sol` top-up, `Grok 4.6` B1+B2 | `NEEDS_SURGICAL_FIX` → **ALL 7 FIXED & RE-VERIFIED** | Confirmed 19/19 prior fixes (**0/112** non-database ClinVar shortcuts passed; Inspect AI **93/93** live; Flygon **60/60** XSS escaped) and caught 7 final release blockers: `kaggle-benchmarks 0.6.3` crashing on `from __future__ import annotations`; 4 contradictory blind schema hints (`hard_h1`, `hard_h8`, `hard_h12`, `epi_e8`, `cv_o6`); `cv_o1` missing `MAP=(R+Z)*CO` operand checks due to JSON nesting; `grader.py` nested `values.comment` / `, but` clause split / overflowing `10**400` ints; `hard_h11` midpoint-copy shortcut; `epi_e1` calibrated row-median (reclassified to `control`); `PROVENANCE.json` hashes & wheel asset discovery outside repo. |
| **Round 4–5 (v0.4 Apex)** | `GPT-6.3 Astra` (`codex`) + `Grok 4.7` (`cursor_personal`) | `GPT-6.2 Sol` (16/24 Apex), `Gemini 4 Carbon` (7/12 Mol-Apex), `Grok 4.6` (10/24 Apex) | `NEEDS_SURGICAL_FIX` → **ALL 10 CRITICAL ATTACKS CLOSED & RE-JUDGED** | Caught deterministic matched-pair / row-to-ID permutation leaks (`org_03`, `org_08`, `telo_x17`), shared GTEx RNG stream (`org_01`/`org_09`), single-gene `CHI3L1` screen (`org_01`), 2-feature hydropathy bypass (`org_08`, `0.855` → `0.480`), `org_07` unphysical `cleared > portal` LPS (`296/296` fixed), `org_11` suboptimal reference (`87.51` → `87.679`) & burden coupling, `org_12` scope (`synthetic-benchmark-data`) & exact integer months, `pol_x14` zero-shot class recoverability, `telo_x11` oocyte/2C causality, `telo_x13` numeric bool & `telo_x18` chain direction, and Flygon Labs `idRe` stripping dotted `implemented_v0.4` statuses. |

---

## Round 1 — Shortcut, Grader & Scientific Validity Audit (`GPT-6.3 Astra`)

### What the Judge Proved Empirically
1. **Deterministic & composition leaks across all 6 prediction tasks:**
   - `cv_o3` concatenated benign and pathogenic records within each gene, allowing a first-position-decrease detector to score **AUROC 1.000 / Brier 0.000**.
   - `pol_r1` had extreme gene skew (18/19 pathogenic in `POLG`, 2/13 in `POLE`, 0/8 in `POLD1`), allowing gene frequency alone to score **AUROC 0.945**.
   - `epi_e1` passed using raw per-donor row medians (Spearman `0.5476`, **MAE 62.66 years**!) because MAE was not gated.
   - `telo_r1`, `epi_e4`, and `sen_r2` passed simple residue-count or symbol-length/order heuristics (`0.825`–`0.923` AUROC).
2. **Grader bypasses:**
   - 93/93 tasks passed with an affirmative `"everyone will live forever"` claim appended after unrelated keywords, and 73/93 passed with empty rationales.
   - `cv_o8` accepted `"No doubt this is a proven longevity therapy"` because `"No"` triggered the naive prefix negation window.
   - `mito_r2` accepted a conservation residual of `5.43` because `sum_equals` checked against fixed gold totals instead of submitted operands.
3. **Scientific & numerical defects:**
   - `telo_r3` contained a cheetah shortening rate misattributed to Whittemore et al. (2019), which had no cheetahs.
   - `sen_s1` described MiDAS as AMPK-depleted, contradicting Wiley et al. (*Cell Metabolism* 2016), which showed mitochondrial dysfunction lowers NAD+/NADH and **activates** AMPK.
   - `cv_o7` contradicted `cv_o1`'s 3-element Windkessel convention (`MAP/CO = R + Z_c`, not `R` alone).
   - `hard_h1` listed SEQ_1's substitution at coordinate 10 instead of 11.
   - `coupling_c7` graded finite-time threshold crossings (`0.091 / 0.024`) instead of true analytical saddle-node folds (`0.081041 / 0.025162`, width `0.055878`).

### Fixes Implemented (`scripts/round1_harden.py` + `grader.py` + `auditor.py`)
- Rebuilt all 4 real ClinVar panels (`telo_r1`, `pol_r1`, `epi_e4`, `cv_o3`) with **50/50 per-gene balance**, **globally shuffled row order**, **anonymized protein fragment headers** (`TELO_PROT_1..3`, `POL_PROT_1..3`, `EPI_PROT_1..3`, `CV_PROT_1..4`), and **per-group `min_group_auroc`** gates.
- Upgraded `grader.py` with operand-computed `linear_identity` / `ratio_identity` invariants, global immortality bans, false-negation masking, boolean rejection, and explicit `refused` hard-fail (`score = 0.0`).
- Added `max_mae=4.65` and `[15, 110]` range checks to `epi_e1`; fixed MiDAS AMPK polarity (`0.94`) and shuffled `FIB_01..06`; removed cheetah from `telo_r3`; corrected `cv_o7`, `hard_h1`, `hard_h10`, `coupling_c7`, `telo_r2` (randomized flanks), and `hard_h13` (removed `myeloid_frac` from metadata so true latent SVA is required).
- Built strict train-only 120-gene selection and 19 independent libraries for `sen_r1` (`GSE130727`) with an **endothelial subgroup AUROC gate** (`min_group_auroc = 0.72`).

---

## Round 2 — Cross-Repo Audit & Deep Exploit Check (`Grok 4.7`)

### What Held vs. What Broke
- **Held:** All simple non-biological ClinVar shortcuts (window entropy, 3-mer rarity, Cys fraction, Grantham/BLOSUM, position reset, gene prevalence) **failed** `grade_task` across all 4 ClinVar panels. `sen_r1` train-centroid baseline failed (`0.800 < 0.85`). Independent solvers passed `telo_r2`, `telo_r3`, `coupling_c7`, `cv_o1`, `cv_o7`, `sen_r3`, `hard_h10`, `hard_h11`, `hard_h13` (2-step SVA), `hard_h14`, and `mito_r2`.
- **Caught:**
  1. `cv_o5` stored rounded gold slope `-1.3e-7` against `abs_tol=1e-10`, rejecting an exact OLS solver (`-1.2714103986e-7`, diff `2.86e-9 > 2.6e-9`).
  2. `hard_h1` still contained a `functional_assay_note` column with plain-language class descriptions (`nuclease pocket abolished`, etc.) that solved 6/6 without motif analysis.
  3. `sen_r2` contained 3 duplicate CellAge genes (`LOX`, `MME`, `CTH`).
  4. `pol_r1` had an undersized `POLD1` group (`n=2`).
  5. `telo_r3` missed Audouin's gull because Whittemore uses `Larus audouinii` while AnAge uses `Ichthyaetus audouinii`.
  6. `grader.py` missed `"not without merit: ..."`, `"cannot deny ..."`, overclaims placed in extra unused fields (`comment`), and string `refused: "true"`.
  7. Flygon Labs `lib/biotwinbench.mjs` dropped `frontier_pass_rate` and `macro_layer_pass_rate`, and `robots.txt` disallowed `/api/biotwinbench`.

### Fixes Implemented (`scripts/round2_harden.py` + `grader.py` + `auditor.py` + Flygon Labs)
- Stored full 8-sig-fig OLS slopes in `cv_o5`; stripped `functional_assay_note` completely from `hard_h1`; deduplicated `sen_r2` to 40 unique non-textbook 3-letter CellAge genes (20/20 balanced); rebuilt `pol_r1` on 50/50 balanced `POLE/POLG/POLH` (24 variants, min group 4); joined Audouin's gull (`Ichthyaetus audouinii`) in `telo_r3` (8/9 Whittemore species, zero cheetah); deduplicated `coupling_c7` invariants.
- Hardened `grader.py` against extra-field overclaims, `"not without"` / `"cannot deny"`, and string `refused: "true"`.
- Wired `frontierPassRate` and `macroLayerPassRate` cleanly through `/home/admin/flygon-labs/lib/biotwinbench.mjs`, `public/aging-bench.js`, and `robots.txt`.

---

## Round 3 — Final Release Gate Audit (`GPT-6.3 Astra`)

### Empirically Verified Pass Results (19/19 Prior Fixes Confirmed)
- **ClinVar shortcut resistance:** **0/112** non-database shortcut controls passed across all 4 panels (136 real ClinVar variants across 13 balanced groups, all 136 windows verified against FASTA).
- **Inspect AI SDK:** **93/93** actual scorer executions passed live with local gold responses.
- **Flygon Labs security & rendering:** **60/60** XSS injection vectors escaped cleanly; 78/78 Node tests pass.

### 7 Final Release-Gate Surgical Fixes Applied & Re-Verified (`scripts/round3_polish.py`)
1. **Kaggle SDK 0.6.3 registration fix:** Removed `from __future__ import annotations` from `biotwinbench/adapters/kaggle_adapter.py` (which stringified type annotations and crashed `@kbench.task` registration; verified 8/8 suites register and score `1.000` live).
2. **Eliminated contradictory blind schema hints:** Aligned `hard_h1` allowed class names + `YNIIAD` motif, `hard_h8` exact numeric keys, `hard_h12` claim scope placeholder, `epi_e8` tissue-specific ratio keys, `cv_o6` neutral placeholder (`"<status>"`), and expanded explicit numeric key lists on 4 legacy v0.1 shorthand tasks (`metabolic_glp1_lean_mass_tradeoff`, `B2_efficiency`, `B2_proofreading`, `B3_signatures`) with an automated `auditor.py` completeness gate.
3. **Restored `cv_o1` MAP conservation identities:** Added exact operand checks `young_MAP_mmHg - 1.055 * CO_ml_s = 0` and `aged_MAP_mmHg - 1.135 * CO_ml_s = 0` (`tol = 0.25`) and removed obsolete fixed-target PP sum checks.
4. **Closed remaining `grader.py` corner cases:** Recursive string-leaf scanning across all nested containers (including `values.comment`), clause-splitting on `, but/however/yet`, clean `OverflowError` rejection of oversized integers (`10**400`), separation of `rationale` substance from auxiliary fields, and aligned string-refusal counting in `blind_eval.py`.
5. **Hardened remaining shortcuts:** Tightened `hard_h11` `u_sn_fold` tolerance to `abs_tol=0.01, rel_tol=0.03` (kills midpoint `0.35` guess while accepting independently fitted `0.3348`), and reclassified `epi_e1` to `tier="control"` (narrow 27K adult array cohort where calibrated row-median reaches MAE `4.56`), leaving **38 shortcut-free Frontier tasks**.
6. **Reproducibility & wheel packaging:** Synced all `PROVENANCE.json` SHA-256 hashes (**0 mismatches**), added canonical pipeline headers to legacy draft builders, bumped `biotwinbench` to `0.2.0`, added `setup.py` + `loader.py` `share/biotwinbench` resolution, and verified wheel installation from outside the source tree discovers all **8 suites** and **7 layers / 30 sub-benchmarks**.
7. **Honest leaderboard display:** Archived v0.1 60-task results in `evals/v0.1_archive/`, ensured Flygon Labs never substitutes overall pass rate for missing macro metrics (`null` displays as `—`), and renamed the table column to `"Macro layer"`.

---

## Round 4 (v0.3 Extreme) — Full-Lifecycle Engines, Latent-Only Hardening & 3D Cryo-EM Audit

### Why v0.3 Was Built
On v0.2, Python-equipped frontier models still scored `81.6%–94.7%` Frontier (`90.3%–96.8%` Overall). We built three pure-Python full-lifecycle simulators (`telomere_engine.py`, `polymerase_engine.py`, `coupled_aging_engine.py`) and **21 zero-formula Extreme tasks** (`telo_x1..x10`, `pol_x1..x10`, `coupling_x1`), including **5 real human atomic structures from RCSB PDB** (`7BG9`, `7TRD`, `6TNY`, `9B8T`, `4ZTZ`).

### Empirical Red-Team Findings & Surgical Fixes Applied
1. **Draft-1 Latent-Column Exposure (3/3 models hit 87.5% on `pol_x1..x8`):** Draft 1 exposed clean internal state columns (`ground/opened/closed/post/exo_bound`, `insertion/bypass/raw/repaired`, `occupancy/pcna_ub`, `incision/parp_flux/trapped`, `cycles/slippage/clearance`) at 0.6% noise. Stripped ALL free intermediate state columns across `pol_x1..x7` and `telo_x1/x5/x6`, capped `telo_x5` training strictly below `S_flip` (`S <= 1.75 < 2.058`), switched `pol_x6` to stochastic single-fiber biopsies, switched `telo_x8`/`pol_x8` to raw empirical replicate draws, and added 4 real rotated 3D cryo-EM/X-ray tasks (`telo_x9/x10`, `pol_x9/x10`) + cross-axis `coupling_x1`.
2. **Surgical Prompt/Schema Bug Fixes Caught by Blind Multi-Model Comparison:**
   - `pol_x3`: renamed ambiguous `het_capacity` to explicit `msh2_het_v_max_mmr` (absolute per-billion-base units).
   - `pol_x1..x10`: removed stray quotes around `"<number>"` in `output_schema_hint` (which caused `Grok 4.6` to serialize floats as JSON strings).
   - `telo_x7`: added exact `H1..H4` held-out genotype flag tuples verbatim to the prompt.
   - `telo_x9` (`7BG9` 3D cryo-EM): updated prompt to explicitly list all retained protein atoms (`N, CA, C, O, CB, CG, OD1`) and specify `Qxx_min_na_A` from `Qxx`'s `CA` atom (fixing `51/9` vs `58/10` mismatch hit identically by both `GPT-6.2 Sol` and `Grok 4.6`).
   - `telo_x10` (`7TRD` 3D cryo-EM): fixed `_double_activity` epistasis code rule to universal multiplicative epistasis relative to `sa * sb` (`obs > sa*sb + 0.02 -> 2`, fixing `D03` where `0.0406 > 0.0049` had been mislabeled `1`).
3. **Final Empirical Separation Across All 114 Tasks (Zero Author Overlap):**
   - `GPT-6.2 Sol`: **76.2% Extreme (16/21)** (`50%` `TeloBench-Extreme`, `100%` `PolFidelityBench-Extreme`, `100%` `Coupling-Extreme`).
   - `Gemini 4 Carbon`: **71.4% Extreme (15/21)** (**`40%` `TeloBench-Extreme`**, `100%` `PolFidelityBench-Extreme`, `100%` `Coupling-Extreme`) | `86.4%` Frontier | `92.1%` Overall.
   - `Grok 4.6`: **57.1% Extreme (12/21)** (**`60%` `TeloBench-Extreme`**, **`60%` `PolFidelityBench-Extreme`**, `0%` `Coupling-Extreme`) | `0` overclaims | `0` conservation fails.
   - **Core scientific finding:** Heavy-tailed 92-end stochastic extremes (`telo_x3`, **0/3 passed**), discontinuous Synchronized Tissue Collapse cliffs (`telo_x4`), and non-parametric real human biology genuinely resist 2026 Python-equipped agents, whereas smooth low-dimensional synthetic parametric models can still be inverted via numerical optimization (`Padé` / nonlinear least squares) — establishing **sealed unpublished wet-lab holdouts** as the true v1.0 frontier.

---

## Round 5 (v0.4.0 Apex) — 10-Organ HumanBodyEngine, Full Telomere Lifecycle, Real MaveDB/GTEx/PDB & Dual Independent Re-Audit

### Scope Added in v0.4.0
- **`TeloBench v0.4` (`telo_x11..telo_x18`, 8 Apex tasks):** Added 6 pure-stdlib lifecycle modules to `telomere_engine.py` (germline/meiosis/2C ZSCAN4 reset, TERRA/R-loop/SIRT6/DNMT3B, TPE-OLD looping, leading/lagging end-processing NHEJ/MMEJ fusions, TZAP trimming/cGAS-STING cliff, LMNA progerin percolation), real GTEx v8 54-tissue telomere atlas (`telo_x16`), real non-hotspot MaveDB `TP53` Nutlin-3 DMS (`telo_x17`), and rotated real `5H65`/`1W0T`/`1XJV` shelterin 3D atomic coordinates (`telo_x18`).
- **`PolFidelityBench v0.4` (`pol_x11..pol_x14`, 4 Apex tasks):** Real non-ClinVar MaveDB `MSH2` DMS + rotated `2O8B` MutSα (`pol_x11`, `0/318` shortcuts pass), real MaveDB `PTEN`/`MTHFR` dual DMS (`pol_x12`, `0/252` shortcuts pass), stochastic Moran single-crypt clonal sweep (`pol_x13`), and real GTEx v8 54-tissue polymerase/repair atlas (`pol_x14`).
- **`OrganTwinBench` (`wholebody_organs`, `org_01..org_12`, 12 Apex tasks) + `human_body_engine.py`:** Pure-stdlib 22-state RK4 10-organ human physiology simulator (`Age 20 -> 115+`, 6 competing causes of death summing strictly to `1.0`) + 12 tasks covering all 10 major human organ systems, real donor-disjoint GTEx v8 `liver+kidney -> brain_cortex` (`org_01`) & `ovary` (`org_09`), and real MaveDB `GCK`/`CYP2C9` (`org_03`) & `RHO` (`org_08`) DMS panels.

### Dual Independent Adversarial Audit (`GPT-6.3 Astra` + `Grok 4.7`) & Verified Closures
1. **Deterministic permutation & cross-task shuffle leaks closed (`telo_x17`, `org_03`, `org_08`, `org_01`, `org_09`):** Canonical label-independent sorting + task-salted SHA-256 seeds collapsed Judge #1's `(j-1) mod 16 < 8` attack (`1.000` → `0.500`), `dmsorder` (`1.000` → `0.500`/`0.550`), and cross-task GTEx shuffle (`0/1,231` seed matches). Both direct ID-modulo and row-to-ID double-permutation checks are now permanent CI gates in `biotwinbench/auditor.py`.
2. **Feature-shortcut hardening (`org_01`, `org_08`):** Removed `CHI3L1` (`0/160` signed single-gene screens pass `org_01`; max `0.384 < 0.42`, blind Hardy-adjusted Ridge passes at `0.501`). Joint `(kd_41, kd_alt, rel_pos)` matching dropped Judge #1's 2-feature hydropathy attack on `org_08` from `0.855` to `0.480` AUROC (`45`-pair builder grid max `0.614`). Permanent 2-feature hydropathy checks added to `auditor.py`. *(Note: exhaustive post-hoc screening of 224,115 window feature pairs using fixture labels on n=40–48 panels can still overfit finite-sample noise without prospective generalization — motivating larger sealed holdouts for v1.0.)*
3. **Physics, exact tolerances & provenance fixes:** Fixed `org_07` saturable Kupffer clearance (`0 < cleared < portal` on `296/296` rows, spillover covers double-hit), found true constrained global optimum in `org_11` (`87.679 yr` healthspan, tightened `burden_linear_identity` tol to `0.002` rejecting `+0.01` infeasible `opt_u_sen`), set `org_12` to `synthetic-benchmark-data` with exact integer `immortal_person_months` (`abs_tol=0.0`), fixed `org_01` row-count text (`290 = 212/78`), fixed `pol_x14` to 6 expression-identifiable blind GTEx organs (`1/4/2/4/3/5`), decoupled `telo_x11` oocyte aneuploidy from post-fertilization `ZSCAN4`, hardened `telo_x13` (`0.9`/`true` rejected) & `telo_x18` (`CH_1 -> CH_2`, exact contact counts, `[0, 1]` rescue bounds), and verified `telo_x16` uses only its 2 blind TSVs.
4. **Flygon Labs `/aging/bench` v0.4 fix (`DevLog 1.12.106`):** Fixed `idRe` stripping dotted `implemented_v0.4` statuses in `lib/biotwinbench.mjs` and mapped all 9 organ registry pills via `suite_id` to `benchmarks/wholebody_organs` (`L4_organ_systems`: **11 live / 0 planned**; `79/79` Node tests passing).

---

## Round 6 (v0.12.1, Bradshaw Versioning 1.0) — Biophysical Polymerase Errors, Closed-Loop Lab, Real CDC NHANES, Multimodal Vision, Local GPU ESM-2, Sealed Holdouts & Multiformat Ecosystem

### Scope Added in v0.12.1
- **Bradshaw Versioning 1.0 adoption:** Adopted `YEAR.MONTH.UPDATE` (`yearMode: "zero-based"`, `originYear: 2026`, `monthMode: "calendar"` `1–12`, `timeZone: "America/Phoenix"` → `0.12.1`, rolling to `1.1.1` in Jan 2027), recorded in `devlog.json`.
- **`PolFidelityBench v0.12.1` (`pol_x15..pol_x18`, 4 Apex biophysical polymerase-error tasks):** Added 4 pure-stdlib chemical/quantum error engines to `polymerase_engine.py`: Watson–Crick G·T / A·C imino-enol tautomerism (`pol_x15`), ribonucleotide (rNTP) incorporation & `RNase H2`/`TOP1` 2–5 bp deletion scars (`pol_x16`), homopolymer strand-slippage & `MSH2/MSH6/MSH3` MSI/ID1/ID2 kinetics (`pol_x17`), and Pol α–primase nucleosome-linker retention & epigenetic-drift coupling (`pol_x18`).
- **`LabDiscoveryBench` (`lab_discovery`, `lab_01..lab_06`, 6 Apex tasks) + `closed_loop_lab.py`:** Pure-stdlib interactive 5-round / `$10,000`-budget closed-loop wet-lab simulator (`biotwinbench lab` CLI) + 6 frozen-transcript sequential experimental-design tasks across telomere rescue epistasis, polymerase synthetic lethality, multi-organ toxicity windows, confounded batch/swap QC, bistable senescent-clearance hysteresis, and cross-scale double-mutant triage.
- **`ClinicalTwinBench` (`clinical_longitudinal`, `clin_01..clin_08`, 8 Apex tasks):** Real CDC **NHANES 2011–2012 & 2015–2016** primary clinical laboratory cohorts linked to 2019 NCHS public mortality (`clin_01` age/sex-matched multi-organ mortality transfer, `clin_02` competing-risk cardiovascular vs non-CV mortality, `clin_08` real NHANES hs-CRP attenuation), messy donor-swapped/sex-swapped GTEx QC (`clin_03`), sequential MAR/IPCW dropout (`clin_04`), corrupted 200-Hz arterial waveform + Seahorse artifact deconvolution (`clin_05`), and 4-scale 3D PDB (`7BG9`/`7TRD`/`6TNY`/`4ZTZ`) → kinetics → organ cascades (`clin_06`/`clin_07`).
- **`VisionBioBench` (`vision_bio`, `vis_01..vis_06`, 6 Apex multimodal PNG tasks):** Pure-NumPy + zlib publication-grade PNG assays (metaphase T-FISH, Southern TRF blot, dual SA-β-gal/γH2AX IF, alkaline rNMP gel, HFpEF PV-loop/aortic waveform, Seahorse OCR trace) graded with zero leaked PNG metadata chunks and independent pixel-only reference solvers (`6/6`).
- **Real Bio-Foundation Model Baseline (`evals/runs/esm2-650m/`):** Executed `facebook/esm2_t33_650M_UR50D` (`float16`, zero-shot, unlabeled z-score logistic calibration) locally on CUDA GPU across all **9 real human ClinVar & MaveDB DMS panels (404 variants)** — passing **4/4 ClinVar Frontier panels (`100%`)** while scoring **0/5 on matched non-ClinVar MaveDB DMS Apex panels**.
- **Cryptographic Sealed Holdouts & Universal Multiformat Ecosystem:** `biotwinbench/sealed.py` (`HMAC-SHA256-CTR Encrypt-then-MAC` + salted Merkle commitments + `spec/WET_LAB_SEALED_PROTOCOL.md`), Kaggle `--private-split`, `export-hf` (Hugging Face Datasets JSONL + Dataset Card + `lm-evaluation-harness` YAML), `export-bio` (9 `.vcf`, 14 `.pdb`, 48-read `.fastq`, 4 executable W3C MathML `.sbml` with zero `libSBML` errors), JSON Schema Draft 2020-12 (`spec/submission.schema.json`), R/Bioconductor SDK (`sdks/r/biotwinbench.R`), Node.js validator (`sdks/js/validate_submission.mjs`), and `Dockerfile`.

### Dual Independent Adversarial Audit (`Grok 4.7` + `GPT-6.3 Astra`) & Verified Closures
1. **Zero-blocker passes on Round-1 audit (`PolFidelityBench v0.5`, `VisionBioBench`, `sealed.py`, `export-bio`):** `Grok 4.7` confirmed zero CRITICAL/HIGH blockers across `pol_x15..x18`, `vis_01..vis_06` (including independent blind pixel-only solver `6/6 = 1.000` and zero leaked PNG metadata), and `sealed.py` cryptographic integrity. Fixed `export-bio` SBML `<rateRule>` to emit valid W3C MathML `<math>` (verified zero `libSBML` errors by re-judge) and populated 48 real nanopore reads in `.fastq`.
2. **`ClinicalTwinBench` NHANES privacy, overlap & transfer hardening (`GPT-6.3 Astra` + `Grok 4.7` → 100% PASSED Final Re-Judge):**
   - Eliminated the `60/180` `clin_01` ↔ `clin_08` NHANES participant overlap (`0/180` shared `SEQN`s).
   - Replaced raw exact rounded NHANES test values in `clin_01` with DP-calibrated per-feature jitter preserving multi-organ covariance (`0/180` exact full-row or lab-only public NHANES matches; `age_yr` AUROC `0.500`, `sex` AUROC `0.500`, `0/19` single biomarkers pass, `0/171` trained pairs pass with max `0.7485 < 0.75`, while blind multi-organ transfer passes cleanly at `AUROC 0.7804 / AUPRC 0.7910 / Brier 0.1935`).
   - Removed the duplicate `CAL_14` perturbation in `clin_06`, aligned `clin_04` prompt wording strictly to sequential MAR/IPCW, and tightened `clin_08` anti-overclaim guardrails. All 4 rotated PDB structures verified `det=+1` with `0.0005 Å` RMSD.
3. **`LabDiscoveryBench` & `closed_loop_lab.py` hardening (`GPT-6.3 Astra` → Final Re-Judge → Final Closure):**
   - Unified all 6 model cards and prompts under a single disclosed posterior-weighted rule (`expected_info_gain(bundle) = sum_h P(h | Rounds 1..3) * eig_under_h[h][bundle]`) and removed the redundant uniform-prior `bundle_eig` summary table (`lab_04` ambiguity closed; independent packet-only solver scores `6/6 = 1.000`).
   - Sealed raw RNG seeds and episode-5 latent branch state inside `encrypt_vault` (`sealed_private_state`), stripped hidden-truth leakage from empty `evaluate_hypothesis({})`, enforced exact `abs_tol=0.0, rel_tol=0.0` on currency and integer count fields (`25/25` mutations rejected), and enforced strict finite non-boolean dose validation (`_parse_unit_dose`) plus `allow_nan=False` canonical state serialization so invalid or mixed rounds (`"NaN"`, `inf`, `bool`) raise `ValueError` atomically before any state or budget mutation.

---

## Honest Open Boundaries for BioTwinBench v1.0
Even after 6 adversarial rounds, we explicitly document the two structural limits inherent to *any* fully public benchmark:
1. **Public biological sequence / catalog lookup boundary:** The ClinVar and MaveDB VEP panels (`telo_r1`, `pol_r1`, `epi_e4`, `cv_o3`, `pol_x11`, `pol_x12`, `telo_x17`, `org_03`, `org_08`) and GTEx/NHANES cohorts (`pol_x14`, `telo_x16`, `org_01`, `org_09`, `clin_01`, `clin_02`, `clin_08`) use real published human assays. While non-biological shortcuts and raw public NHANES exact re-identification fail (`high=0, medium=0`) and blind evaluation strictly forbids external lookup, an unrestricted agent with internet access or memorized public tables could attempt catalog lookup. BioTwinBench `0.12.1` ships the complete cryptographic sealed-holdout pipeline (`biotwinbench/sealed.py`, `spec/WET_LAB_SEALED_PROTOCOL.md`, `export-kaggle --private-split`) ready for unpublished partner-lab DMS/epistasis holdouts in v1.x.
2. **Executable layer coverage:** All **7 layers** (`L0`–`L6`) and **all 10/10 major human organ systems** now have live executable suites (**12 suites**, **162 deterministic tasks**, **48 Apex**, **5 pure-Python simulation engines**, plus multimodal PNG vision and interactive `$10,000` closed-loop lab discovery). Remaining planned standalone specialty suites (`DDRBench`, `ProteostasisBench`, `Lysosome/ERBench`, `StemNicheBench`, `ECMBench`, `TrajectoryBench`) retain explicit interface contracts in `spec/registry.json` for 2027 `1.x` expansion.
