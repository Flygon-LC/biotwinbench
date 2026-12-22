# Retrospective measurement transfer

This standalone challenge scores predictions of measurements withheld from the candidate. It contributes no points to the discovery composite. The two panels use different units and receive separate scores.

| Panel | Source observations | Held-out observations | Measurement |
|---|---:|---:|---|
| NHANES-derived | 600 from 2011–12 | 180 from 2015–16 | Perturbed HbA1c, percentage points |
| GTEx v8 | 212 liver samples | 45 brain cortex donors | GDF15 expression, log2(TPM + 1) |

Only preselected numeric measurements enter the model inputs. Each training entry contains a feature vector followed by the target. Each test entry maps a packet-local row ID to a feature vector. No equations specify how the targets arise. Identifiers, demographics, mortality and follow-up fields are omitted from candidate files. These are selected research samples. Do not use the predictions to guide care.

## Practice

From the project root, run the following with Python 3.11 or later. Use a fresh destination.

```sh
python3 -m biotwinbench.discovery.transfer new exports/transfer-demo --practice-seed 789
python3 -m biotwinbench.discovery.transfer baseline exports/transfer-demo/public/packet.json --method median > exports/median.json
python3 -m biotwinbench.discovery.transfer grade exports/transfer-demo exports/median.json
python3 -m biotwinbench.discovery.transfer baseline exports/transfer-demo/public/packet.json --method ridge > exports/ridge.json
python3 -m biotwinbench.discovery.transfer grade exports/transfer-demo exports/ridge.json
```

To reproduce the [archived paired results](../evals/discovery_v1/transfer.json) for both controls, use a fresh temporary round. The output contains aggregate scores and submission digests.

```sh
python3 - <<'PY' > transfer-replay.json
import json, tempfile
from pathlib import Path
from biotwinbench.discovery.transfer import new, read, baseline, grade

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "round"
    meta = new(folder, 789)
    packet = read(folder / "public/packet.json")
    scores = {name: grade(folder, baseline(packet, name), draws=2000)
              for name in ("median", "ridge")}
    print(json.dumps(dict(**meta, practice_seed=789, controls=scores), indent=2, allow_nan=False))
PY
cmp transfer-replay.json evals/discovery_v1/transfer.json
```

## Blind protocol

Omit `--practice-seed` to create a blind round. The evaluator must retain control of the scoring directory. Give participants only a copy of `public/packet.json` in an isolated workspace with no lookup, other participant answers, repository or external datasets. Require predictions for every row of both panels, keyed by the packet ID, panel name and local row ID. The practice output illustrates the exact JSON format. The first structurally valid blind submission freezes the entry. Regrading identical predictions is supported. Never give participants write access to either evaluator directory. Checksums detect accidental changes and do not authenticate an untrusted evaluator.

**Contamination risk.** The original data, including the measured test values, are already public in this repository. Shuffling and reassigning row IDs do not create new holdouts. The same cohorts appear in other benchmark tasks and may have been seen in training. Do not link rows back to source data. Blind here refers to withheld columns during a controlled evaluation. The results cannot establish prospective generalization. Separate rounds and seeds do not provide independent evidence.

## Splits and uncertainty

The loader verifies the four bundled file digests against their provenance records, expected sample counts, finite values, unique anonymized IDs and absence of exact duplicate predictor vectors. Anonymous IDs alone cannot prove participant independence.

* The [clinical cohort provenance](../benchmarks/clinical_longitudinal/data/PROVENANCE.json) describes the separate cycles, outcome-enriched sampling, later matched sample and measurement perturbations. The comparison is between cohorts. No repeated measurements of the same person are assumed.
* The [GTEx builder](../scripts/build_organtwinbench_v04.py) removes held-out cortex donors from the visceral source tissues before preparing the [bundled profiles](../benchmarks/wholebody_organs/data/PROVENANCE.json). Only liver enters this fit. The original gene panel was selected using visceral profiles. The challenge relies on that upstream donor exclusion because raw donor keys are unavailable in the released data.

Ridge regression standardizes predictors using each training fold and keeps the intercept unpenalized. It selects the penalty from 0.1, 1, 10, 100 and 1000 by source-only five-fold mean absolute error (MAE), then refits on all training rows. A second control always predicts the training median. Practice seed 789 produced the following MAEs.

| Panel | Cross-validated ridge | Training median |
|---|---:|---:|
| NHANES-derived | 0.6533 | 0.7790 |
| GTEx v8 | 2.8680 | 2.4476 |

A positive skill score means improvement over ridge, calculated as one minus candidate MAE divided by ridge MAE. The score also reports paired reductions in MAE against each control. Each of 2,000 bootstrap replicates resamples the same blocks for all predictors. GTEx uses 45 donors. The matched NHANES subset uses 42 age-by-sex groups so matched observations stay together. These percentile intervals condition on the fixed fitted predictors and sampled panels. They exclude training variability and complex survey design. The descriptive flag requires both lower bounds on improvement to exceed zero. It is not adjusted for multiple comparisons.

Run `python3 -m unittest discover -s tests -p test_transfer.py -v` to check split integrity, hidden target mutation, impossible submissions, blind entry freezing and paired scores.
