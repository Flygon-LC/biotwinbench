# BioTwinBench · Next visit protocol

This extension keeps the previous nine tests and adds one. It asks two separate questions.

1. Does a calibrated transition improve on the old synthetic readouts for the next physical assessment? Does including the simulator's drift improve on the same transition refitted without it?
2. Can entrants use validation errors to choose a reliable mixture of forecasts under a change in follow-up completeness?

An entrant may set the simulator's weight to zero. Rankings measure forecast selection, so the direct simulator comparison is reported separately regardless of rank.

## Frozen design

Use the [Rancho Bernardo selection](extension_people.md). Fit on 160 four-wave participants. Rank on the additional 224 returnees, with **221 people and 213 grip outcomes reused from Mobility**. The earlier Physical and Trajectory test participants (161) form a separate, unranked repeat. Never estimate coefficients on either evaluation group. All results are retrospective. We know previous aggregate errors. No claim of unpublished data, complete isolation or independence across tracks is justified.

The [entrant instructions](../evals/visit/INSTRUCTIONS.md) define the eight component forecasts, penalties, weight constraints and metric. Split the development participants in sorted pseudonym order by index modulo five, refitting inside every fold. Freeze the simulator, development packet, entrant scoring code and digest of both test groups' aggregate moments before invitations. Record raw submissions and freeze their digests before computing test scores. The provider budget is a soft target. Missing or invalid entries receive no score or rank. The administrator shares a model with the Astra entrant, which works in a separate session. Participants may have seen the source data or project context.

## What changed in the simulator

The original and combined models retain [their previous readout](personal_simulator.md). The new [physical transition](../biotwinbench/simulators/physical_dynamics.py) uses the combined ten-system path as a prior. Its state is the log of grip divided by lean mass (log grip minus log lean), log lean mass and log subtotal fat. The grip ratio is a summary of function per unit of measured lean tissue. It does not directly measure muscle quality.

At each step, difference the synthetic log states at successive nominal ages for the expected transition. Use zero synthetic drift for subtotal fat. Subtract the preceding expected transition from the measured log changes. Predict the next state by adding both the expected transition and the development-fitted residual correction to the current state. Estimate each correction by regressing the observed change minus the corresponding drift on standardized demographics, current log states and the preceding residual changes. Fit a free intercept. Return to kg by exponentiation and recombine strength and lean mass. The new transition is an observation model on top of a common age curve. It does not estimate individual cell states or modify unobserved organ dynamics. Only one step is scored.

## Analysis

Each outcome uses 75% centered and 25% uncentered points against repeating the last value. Average the three scores. Round each outcome, Next visit and cumulative Overall to six decimals in sequence. Keep nine tenths of the [previous Overall](personal_plan.md), adding one tenth of Next visit. This incremental weighting is a design choice. It preserves the relative weights within the nine previous tests. Only complete entrants rank. Equal scores share a rank. Compare persistence, local and joint ridge cumulatively. All other controls remain specific to this test.

Compare the calibrated simulator directly with the combined and original readouts, repeating the last value, local and joint ridge, and the drift-free refit. Report kg root mean square errors and the middle 95% of score differences over 2,000 paired participant resamples of the 224, seed 23122026, keeping all outcomes together and fitted models fixed. A positive lower bound against the drift-free refit and both regression controls is required to claim a gain beyond those controls here. Ranges are descriptive, with no adjustment for multiple comparisons. Do not generalize to other studies, treatments, all older adults or validated mechanisms.

Separately assess grip in [55 dental rehabilitation follow-ups](visit_external.md). Only grip and age transfer. Use a reduced two-visit calibration and compare with persistence, averaging, the unadjusted combined path and a matched refit without physiological drift. Keep these different visit intervals and uncertain units out of the ranking. This cannot test the full three-channel transition or a dental intervention effect.
