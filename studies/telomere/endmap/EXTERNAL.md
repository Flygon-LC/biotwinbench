# Can a second lab reproduce the gap?

[Read the original analyses](README.md) or [view the four studies](demo.html). The external check targets one exploratory observation. Does the fixed chromosome-end map align more closely with fibroblast ranks than with paired iPSC ranks? Use independent observations and keep the original map fixed. The script reads summary measurements locally and produces one aggregate report. There is no upload, API, model service or external dependency.

## Try synthetic data

From the folder containing this document, use Python 3.11 or later. Only `replicate.py` and the adjacent `map.json` are required. Choose a fresh example filename.

```sh
python -IS replicate.py --example > example.json
python -IS replicate.py --input example.json
```

These invented numbers demonstrate the interface. They provide no biological evidence.

## Before evaluating a separate cohort

Document eligibility, independence from the discovery studies, technical handling, batch balance, selection of one pair per donor and the expected analysis before looking at scores. Retain all eligible donors regardless of outcome. Report technical limitations, including any differences in coverage and assay. Use only data authorized for this purpose in an approved environment. Keep identifiers, sequences and records out of this tool, chat, version control and publication. Review the output against local disclosure rules before sharing anything. The script cannot detect duplicates across pairs, prove independence or enforce permissions.

Use the example as the input schema. The arm array lists the exact 38 labels from [the reference file](map.json), once each. Order is arbitrary provided it is consistent across the file. Each element of `pairs` contains the two keys `fibroblast` and `ipsc`. Each holds 38 entries. Each entry is either null for unavailable or an array of the arm's positive arithmetic mean length and positive integer number of observations. Use the same measurement definition across samples. The score requires ranks only, so common changes of scale within a profile do not matter.

The map digest is `5a5f1e4bbc4b82dbe6c7aec7df43f25e0458c209e5ff155f1f7766ca85b82c15`. Columns are GA4K and Karimian ranks from [Zhou et al., Fig. 1d](https://doi.org/10.1038/s41467-026-78944-5). For each pair retain ends with at least 20 readings in each sample. Require at least 20 such ends for that donor and at least six eligible donor pairs overall. These external eligibility rules were set after discovery. All six original pairs qualify. Constant profiles yield an error. The six-pair minimum does not provide a power calculation or a privacy guarantee.

## Interpret the output

Rerank the two source columns on the retained ends, average them and take midranks of this consensus. Compare its Spearman correlation with each profile. A positive mean difference favors fibroblasts. The paired range resamples donors 5,000 times, holding their paired profiles together. The exact two-sided sign test omits ties and tests the balance of positive and negative differences. It differs from the magnitude-based within-donor swaps in the original audit. For the original observations the primary means, difference and win count must agree. Run `python -m studies.telomere.endmap.verify ./data --check` at the replay root after obtaining the public files to check that equivalence.

An informative replication would have a positive lower bound on the average difference and concordant signs across independently balanced batches. Even then, differences in measurement, selection and cellular variability would remain plausible explanations. No outside replication is claimed.
