# Stanford iPOP four-visit forecast

The task asks how well two early blood panels predict the next two panels in other people. Each trajectory covers roughly 18 months. The measurements are proxies for several physiological systems. They cannot identify a mechanism of aging or establish that two organs cause changes in one another.

## Source and scope

The [Stanford iPOP download page](https://med.stanford.edu/ipop/data-download.html) links to the [public data portal](http://hmp2-data.stanford.edu/). We used only the [visit table](http://hmp2-data.stanford.edu/script.php?table=visit) and [clinical matrix](http://hmp2-data.stanford.edu/script.php?table=clinical_tests). The [longitudinal study](https://doi.org/10.1038/s41586-019-1236-x) describes regular visits and extra sampling around health events. The [aging analysis](https://doi.org/10.1038/s43587-024-00692-2) describes public access in its data availability statement. Both files were accessible without an account. We found no explicit license for republishing individual records, so the benchmark distributes only aggregate moments. No restricted RNA data enter this panel.

Use the original clinical scale for glycated hemoglobin (`A1C`), creatinine (`CR`), alanine aminotransferase (`ALT`), hemoglobin (`HGB`), HDL cholesterol (`HDL`) and white blood cell count (`WBC`), in that order. The clinical file does not specify units. The forecast uses standardized values.

## Visits and timing

1. Match the 969 clinical rows to 1,416 portal visits by exact `VisitID`. Skip unmatched visits and repeated assay keys. Each file uses its own participant codes. The builder verifies a one-to-one mapping across matched rows and uses the portal code for partitioning.
2. Require both event labels to read `Healthy`. Of 567 such clinical rows, 565 have matching visits. Keep six finite numeric values at the same visit. Missing and censored results, including six ALT values below detection limits, are excluded. This leaves 543 visits in 101 people, of whom 65 have at least four complete visits.
3. Treat differences in the integer `CollectionDate` offsets as days. Only differences within a person matter. Require four strictly ordered dates with each gap between 90 and 270 days inclusive. Choose the tuple minimizing the sum of squared deviations of the three gaps from 180 days, breaking ties by earliest date tuple. No measured magnitudes determine this choice. Complete follow-up, health status and visit timing are retrospective inclusion criteria, so results pertain to observed repeat attenders.
4. Sort the 54 eligible participants by the SHA-256 digest of the UTF-8 portal subject code. Allocate the first 27 to development and the remaining 27 to evaluation. Keep all four visits together. Approximate each gap by one model step. Exact time intervals vary and are absent from the moment matrices.

| Gap in days | Development median (range) | Evaluation median (range) |
| --- | ---: | ---: |
| Visit 1 to 2 | 168 (91–224) | 181 (90–233) |
| Visit 2 to 3 | 187 (91–256) | 180 (91–233) |
| Visit 3 to 4 | 198 (91–267) | 188 (104–237) |
| Visit 2 to 4 | 379 (193–523) | 364 (220–428) |
| Visit 1 to 4 | 548 (305–629) | 550 (362–636) |

## Aggregate format and replay

Compute one mean and population standard deviation per measurement using the first two visits of the **development subjects only** (54 observations per measurement). Apply the same transformation to all visits in both halves. For each person, concatenate a leading 1 and four six-element standardized vectors in chronological order. The 25-by-25 matrix is the mean of their outer products, with equal participant weight. For any fixed vector of linear error coefficients `c`, the panel mean squared error is `cᵀ M c`. No individual-level output is required. Round means, standard deviations and matrix entries to nine decimal places after computation.

The [builder](../scripts/build_v2_ipop.py) checks the SHA-256 of both downloads. Stanford advertises these two resources over HTTP. Preserve the original bytes, including line endings. A portal formatting change will require review before rebuilding.

```sh
mkdir -p raw-ipop
curl -fL 'http://hmp2-data.stanford.edu/script.php?table=visit' -o raw-ipop/visit.html
curl -fL 'http://ipop_public.gbsc.os.scg.stanford.edu/HMP/clinical_tests/clinical_tests.txt' -o raw-ipop/ipop_public.gbsc.os.scg.stanford.edu.txt
python3 scripts/build_v2_ipop.py raw-ipop rebuilt-ipop
```

The outputs are `ipop_train.json` and `ipop_test.json`. Their small samples, public provenance and shared collection site limit generalization. This split tests transfer to other participants in one study. It cannot establish performance in a new population or verify that models had never encountered the study.
