# A locked comparison for a new independent batch

This optional two-step tool applies the cell-line model to rank an independent batch of archived tumor assays locally. Its two controls use the same information separately. The purpose is to detect failure across studies and within tumor types. It supplies aggregate research diagnostics only. Do not use this software for health decisions or send records to us.

## Before any outcome is opened

Choose a genuinely independent study with both activity calls and relative telomere content, separately scored C-circles and subtype information. Specify study inclusion, missing-data rules, activity call definition and subtype taxonomy before viewing labels. The outcome definition must be independent of both predictors. Select one observation per independent donor. If this cannot be verified, call the run exploratory. A previous study or a split within the published panel cannot count as independent replication.

Use anonymous, study-local integer codes. The first CSV must have exactly this header and no outcome, text identifiers or clinical fields.

```csv
case,type,order,activity
```

Each unique case has an arbitrary integer code, a predeclared integer histology code, the order of telomere content (higher means more, identical values share a code) and a binary activity call. Use 1 for detected activity and 0 for negative. Uninterpretable is missing. Rank the entire input batch together, including ties. Each prediction depends on this batch. No labels are used to estimate probabilities. Keep both input files outside this checkout.

```sh
python -m studies.telomere.heldpanel.challenge /path/to/inputs.csv
```

Record the printed digest, study selection, bundle checksum and analysis plan with an independent witness or timestamp before outcomes are revealed. The digest alone cannot prove temporal order. The outcome keeper should retain the original snapshot. Never transmit the personal crosswalk.

## After unblinding

The second CSV must have exactly the header `case,circle` with the same complete roster and observed 0 or 1 calls. Run in the same environment, supplying the previously recorded digest.

```sh
python -m studies.telomere.heldpanel.challenge /path/to/inputs.csv --commit ORIGINAL_DIGEST --outcomes /path/to/outcomes.csv
```

The scorer checks that the inputs, fixed model file, local protocol and scoring files still match. It reports Brier error, log loss, ranking and predicted versus observed prevalence. Its local screening rule requires over 5% Brier improvement against each control, paired 95% lower bounds above zero (4,000 draws of independent cases within type, scores and batch ranks fixed), and higher concordance against each control among pairs of the same type. A sample without comparable pairs cannot pass. A single small passing batch still needs replication. The code cannot enforce study independence or local permissions. Only release aggregate results where allowed, with sample size, missingness, selection, all controls and failed comparisons. The 26-tumor replay in the tests illustrates a failure.
