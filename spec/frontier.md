# Frontier Transfer

Can a solver learn a stable rule from noisy examples and use it when the inputs change? A round contains five independent draws in each of four fictional system families. Each has two deployments of 48 rows. The candidate receives examples, a description and unlabeled inputs. The evaluator keeps the equations, parameters and clean targets. The [evaluation record](../evals/frontier_v1/README.md) covers the first five fresh packets and the interrupted development pilot.

| Family | Inference problem | What changes |
|---|---|---|
| Contrast | Infer a signed response difference from pairs of six-coordinate states | Larger changes and reversals |
| Instrument | Reconcile three devices from per-observation reference markers | Gain, geometry, handedness and nuisance association |
| Memory | Infer how past events combine in a nonlinear device from ordered traces | Unfamiliar rhythms, amplitudes and reversed order |
| Transport | Separate stable motion from site-specific associations across four sectors | Longer journeys and reversed routing correlations |

These are mathematical stress tests. They do not use observed patient outcomes. A participant can learn this generator family from a public implementation. A serious blind evaluation needs an isolated solver account, fresh instances, a recorded compute budget and ideally additional mechanisms held by a separate custodian. This protocol has its own pass counts. It does not modify the 600-response Discovery score or the historical Frontier tier.

## Run one panel

The operator picks the roster before generation. The folder must be new. A practice seed allows repeatable debugging. Omit it for a new blind panel.

```sh
biotwinbench discovery frontier new exports/trial --models alpha beta --practice-seed 42
biotwinbench discovery frontier new exports/heldout --models alpha beta
```

Give each entrant only a copy of `public.json`. Never grant access to the operator directory, benchmark code, prior pilots or the other submissions. Use a separate machine or account. A shared login cannot enforce that boundary. Each training row is a pair of a feature vector and a noisy scalar. Predict all 48 clean values for each deployment in the original order. The following example makes a training-mean forecast in a solver directory.

```python
from pathlib import Path
import json
from statistics import fmean

packet = json.loads(Path("public.json").read_text())
forecasts = {}
for name, world in packet["worlds"].items():
    mean = fmean(y for x, y in world["train"])
    forecasts[name] = {d: [mean] * len(xs) for d, xs in world["test"].items()}
Path("submission.json").write_text(json.dumps({
    "packet_id": packet["packet_id"], "predictions": forecasts
}))
```

Accept only JSON under 1 MiB, with exactly the issued packet ID and predictions map. Each issued world has `shift` and `reversal` vectors of finite numbers with magnitude at most 100 million. Preflight checks structure without touching labels. Collect the two submissions as `inbox/alpha.json` and `inbox/beta.json` under the operator round. Run preflight on each.

```sh
biotwinbench discovery frontier preflight exports/heldout/public.json exports/heldout/inbox/alpha.json
biotwinbench discovery frontier preflight exports/heldout/public.json exports/heldout/inbox/beta.json
biotwinbench discovery frontier grade exports/heldout
```

The first blind grade binds every entrant's submission before releasing results. Files with extra IDs or an incorrect envelope are rejected. Missing or malformed worlds in a valid envelope count as failures. A missing entrant file blocks grading. For a documented withdrawal, preserve the roster, submit an empty predictions map for that entrant and clearly exclude their row from comparisons. The median is withheld for incomplete entries. Regrading the identical submission is allowed. Hashes detect changes relative to trusted records. An independent witness is necessary to prove when an entry was submitted.

## How scoring works

Train four comparators using only the source observations.

1. Training mean.
2. Standardized linear ridge with unit penalty and an unpenalized intercept.
3. Mean label of the seven nearest training rows in standardized Euclidean distance.
4. Ridge on up to 15 standardized pairwise products, including squares. Select products of standardized inputs by absolute training correlation. Use the same penalty as linear ridge.

For each deployment, compare root mean squared error (RMSE) with the lowest RMSE achieved by any comparator on that deployment. This deliberately allows the comparator to differ between deployments. Skill equals one minus candidate RMSE divided by the best comparator RMSE. Negative values are retained. An effectively perfect comparator stops grading for design review.

A world passes only when **both skills reach 0.25**. This margin was chosen before the pilot. It is a benchmark convention without biological units. Report passes out of 20, coverage, family counts and median worst-deployment skill. A good average cannot conceal failure of one of the two changes within a world. Repeated traces and shared mechanisms make row-level independence assumptions inappropriate.

## Audit and retirement

```sh
biotwinbench discovery frontier check --draws 16
biotwinbench discovery frontier retire exports/heldout exports/retired
biotwinbench discovery frontier replay exports/retired
```

The check uses developer fits with structural knowledge and the same public examples. The retirement command **exports labels and submissions**. Use it only after all feedback has closed and only on synthetic data cleared for release. Never use these archives as new blind challenges. For future human measurements use the [prospective protocol](prospective.md).
