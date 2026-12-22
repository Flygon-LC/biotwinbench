# Impetus Grants proposal — Measuring transfer in aging research

Flygon Labs · BioTwinBench 0.12.2 · December 2026

## Research question

Can a model that ranks clinically annotated variants predict effects in a separate functional assay? In our [five-model evaluation](../TECHNICAL_REPORT.md), ESM-2 650M passed four of four ClinVar panels and one of seven MaveDB panels. ESM-2 150M passed three clinical panels and two experimental panels. These small samples motivate a matched study that accounts for assay, protein and label differences.

## Proposed work

We seek support for data partnerships, independent curation and repeated evaluation. Our first milestone is a signed data-use agreement with an aging research group for a previously unpublished functional dataset. The partner would retain custody of labels until predictions are frozen. No partner is committed yet.

We will document provenance, missingness, assay uncertainty and permissible reuse. Two curators will independently review mappings and reconcile disagreements. We will preregister inclusion rules, split by biological source where possible, compare with simple baselines and report uncertainty across held-out groups. If prospective data access is delayed, a public-data pilot will test the pipeline and be labeled retrospective.

## Deliverables

The release will include a data dictionary, curation log, reproducible scoring package, evaluation receipts and a report of negative as well as positive findings. Code will use Apache-2.0. Redistribution of data will follow source agreements. The existing [holdout protocol](../spec/WET_LAB_SEALED_PROTOCOL.md) provides a starting point for independent review.
