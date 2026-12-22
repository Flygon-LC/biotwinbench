# Registering a prospective aggregate forecast

The [local CLI](../biotwinbench/discovery/prospective.py) records a predefined set of binary questions, one forecaster's probabilities and a later independently supplied resolution. It complements the retrospective FutureBioBench track. The workflow has no network calls and runs separately from the discovery composite.

Use only approved, anonymized aggregate releases with no individual rows, sensitive attributes, clinical decisions or identifiers. The program cannot detect identifying text in question descriptions. Review those descriptions before registration. The example uses fictional index summaries and demonstrates the file formats. No independent partner data or prospective results are included.

For a proposed collaboration, see the [partner inquiry, example and custody checklist](prospective_pilot/README.md).

## 1. Register before outcomes exist

Define each question's source, denominator, measurement window, units, aggregation method, threshold, tie convention and what would make the question unresolvable. Select a baseline using only information available at that time. Use a fresh directory per forecast. Enter timestamps with an explicit time zone, adjusting the example dates to the future.

Save a file named `questions.json` with these fields.

```json
{
  "protocol": "prospective-1",
  "round_id": "demo-01",
  "source_id": "fictional-index-v1",
  "cutoff": "2031-01-01T00:00:00Z",
  "release_after": "2031-07-01T00:00:00Z",
  "questions": {
    "Q1": {
      "question": "Will the January to June 2031 arithmetic mean of all six monthly fictional index values be strictly above 50 points? Unresolved if a month is missing.",
      "baseline": 0.6
    },
    "Q2": {
      "question": "Will the same six-month series have a range of at least 8 points? Unresolved if a month is missing.",
      "baseline": 0.4
    }
  }
}
```

```sh
python3 -m biotwinbench.discovery.prospective register exports/prospective-demo questions.json
```

Retain the printed receipt with an independent witness or timestamping service. Use the receipt as the `registration` field in the next file.

## 2. Freeze probabilities before the cutoff

Save the following as `predictions.json`, replacing the receipt placeholder.

```json
{
  "protocol": "prospective-1",
  "round_id": "demo-01",
  "registration": "REPLACE_WITH_REGISTER_RECEIPT",
  "forecaster": "model-example",
  "probabilities": {"Q1": 0.8, "Q2": 0.25}
}
```

```sh
python3 -m biotwinbench.discovery.prospective freeze exports/prospective-demo predictions.json
```

Arrange independent timestamping of the freeze receipt before the cutoff. Forecasts must be between 0 and 1. An absent ID or null probability records an abstention. Unknown IDs are rejected. The cutoff is exclusive and the CLI accepts one freeze per directory.

## 3. Resolve with the designated independent source

The outcome custodian should keep forecasts hidden from the people adjudicating the outcomes. Use the stored freeze receipt and binary aggregate labels. Supply 1 for true, 0 for false and null or an omitted ID for unresolved. The `as_of` timestamp must fall at or after `release_after` and no later than the local recording time. Save the completed file as `outcomes.json`.

```json
{
  "protocol": "prospective-1",
  "round_id": "demo-01",
  "freeze": "REPLACE_WITH_FREEZE_RECEIPT",
  "source_id": "fictional-index-v1",
  "as_of": "2031-07-02T00:00:00Z",
  "outcomes": {"Q1": 1, "Q2": 0}
}
```

```sh
python3 -m biotwinbench.discovery.prospective resolve exports/prospective-demo outcomes.json
python3 -m biotwinbench.discovery.prospective verify exports/prospective-demo --witness REPLACE_WITH_FREEZE_RECEIPT
```

Resolution is final within a directory. The verifier checks the stage order, protocol, identifiers, receipt chain, timestamps and optional previously stored receipt. It recomputes scores from the three stored records. Local timestamps and chained digests alone cannot establish when a file was produced or whether an entire log was replaced. Preserve independently witnessed registration, freeze and resolution receipts. Verify source identity and actual withholding separately.

## Reading the report

Prediction coverage, outcome coverage and paired coverage all use the original question count. The report lists missing IDs. A missing item prevents a full-panel Brier score. All comparisons use the same matched subset, with no invented outcomes, and return null when no pairs exist.

* Brier loss is mean squared probability error. Lower is better. Improvement is baseline loss minus model loss. Skill is one minus the ratio of model loss to baseline loss and is undefined for a perfect baseline.
* Accuracy and agreement use 0.5 as the positive threshold. Agreement measures how often the two forecasts select the same side.
* Reliability groups estimated probabilities into five bins of width 0.2, left-inclusive with 1 included in the final bin. Each occupied bin reports count, mean forecast and observed event frequency.

The questions can be dependent and selective abstention can bias paired results. Report coverage and source records alongside the scores. To exercise all stages without waiting for a real release, run `python3 -m unittest discover -s tests -p test_prospective.py -v`. The fixtures replace the clock only inside the tests.
