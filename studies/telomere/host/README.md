# Why we did not score the host-age test

After the [direct blood test](../graft/README.md), we asked whether age of the recipient helps predict a methylation marker beyond donor age and time since transplant. The [plan](PLAN.md) required at least 90% of 140 sites and 90% of their absolute coefficient weight across six batches. This was our own coverage criterion. It is not a universal standard for computing this marker.

**The first two batches alone rule out the planned comparison.** [Lu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6738410/) supplied the published DNAmTL coefficient table. Batch 1 has 125 sites, batch 2 has 133 and their intersection has 124, representing 86.89% of the absolute weight. Adding more batches to an intersection cannot improve coverage. Separately, only six groups in batches 5–6 had ages at least ten years apart, short of the ten in the plan. We stopped before calculating marker scores or fitting outcome models. We did not change the cutoffs or drop batches to recover an estimate.

These are data suitability checks. They say nothing about the strength of a host association, measured telomere lengths or the validity of the distinct principal-component estimator used by [Holland et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11113269/).

## Replay

Use Python with openpyxl and a private cache. The script verifies the source digests, selects only the relevant sites during download and reports aggregate coverage. The two array files total about 252 MB. No raw rows belong in the repository.

```sh
python3 -m studies.telomere.host.preflight ~/.cache/biotwinbench/host --download --check
python3 -m unittest tests.test_telo_host
```

Source data from Petter Holland, [DNA methylation data of hematopoietic transplantation patients, v1](https://doi.org/10.17632/j5krtjfj6y.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We intersected site lists and counted groups from the metadata. See [coverage.json](coverage.json). No author endorsement is implied.
