# Private aggregate holdout

Use this optional, offline track for previously collected, consented, anonymized assay summaries. It measures prediction of a normalized aggregate response in unseen groups. It has no included assay data. Keep inputs, round directories, submissions and reports outside the repository. Only the public packet belongs in a solver's isolated workspace.

## Table contract

Supply UTF-8 JSON with exactly two top-level fields, `approved_aggregates` set to `true` and `rows` containing an array. The flag records the custodian's confirmation that the aggregates are authorized for this evaluation, including release of the public fields to the solver. Each row has exactly the following fields.

| Field | Meaning |
|---|---|
| `group` | Private anonymous code starting with `g_` and followed by 16 lowercase hexadecimal characters. Use one code for the entire connected group of related observations. |
| `split` | Either `train` or `test`. Each group belongs to exactly one split. Each split needs at least two groups. |
| `x` | Public object using the same nonempty subset of the feature allowlist on every row. |
| `response` | Aggregate target. Only training responses appear in the public packet. |

The public features are `baseline_mean`, `baseline_sd`, `prior_mean`, `prior_sd`, `reference_mean`, `reference_sd` and `coverage_fraction`. Use finite numbers between 0 and 1 inclusive for features and response. Use a consistent scale fixed before inspecting test targets. The importer rejects duplicate JSON keys, duplicate feature vectors, extra metadata and any feature column equal to the response throughout either split.

The custodian must check that the input is genuinely anonymized and that the codes capture all shared sources across rows. The importer checks codes and fields. It cannot verify consent, detect unrecorded relatedness, establish anonymity from numeric summaries or rule out indirect target leakage. Check feature provenance and release permissions before exporting.

## Export and score

From the checkout root, provide paths to an existing private table and a new round directory under an existing, trusted parent.

```sh
python3 -m biotwinbench.challenge.holdout export --table "$TABLE" --round "$ROUND"
python3 -m biotwinbench.challenge.holdout score --table "$TABLE" --round "$ROUND" --submission "$ANSWER"
```

Export refuses existing destinations. Share only `$ROUND/public/blind_tasks.json`. Rows are sorted by public features, and test IDs are assigned in this order. The public packet ID depends only on released fields. Keep `$ROUND/private/table.sha256` with the evaluator. Scoring checks both the original table bytes against this stamp and the public packet against a fresh reconstruction. Protect the stamp and table together against unauthorized writes.

The answer is a JSON object with `packet_id` copied from the packet and `predictions` mapping every test ID exactly once to a number in [0,1]. Score locally after submissions close and keep the key and scorer inaccessible to solvers. Repeated adaptive feedback can reveal hidden outcomes.

Primary MAE averages absolute errors within each test group, then averages those group means equally. RMSE takes the square root of the equally weighted average of group mean squared errors. The baseline predicts the median training response over all training rows and uses the same group-balanced MAE. Keep these continuous metrics separate from synthetic challenge pass rates.
