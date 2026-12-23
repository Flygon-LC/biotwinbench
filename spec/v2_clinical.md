# Forecasting two later visits in the same people

The pilot uses two independent public disease cohorts. Within each cohort the first two visits supply inputs and the next two are forecast targets. Each person contributes one complete four-visit trajectory to one split. The lung and liver cohorts have different participants, measurements and time scales. Neither tests normal aging, causal links between organs or treatment effects.

## COMET-IPF

The [GEO study GSE132607](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132607) has 276 blood expression arrays across 75 participant identifiers. The [existing GEO reader](../scripts/build_lung_transfer.py) aligns array columns and parses metadata by field name. The [panel builder](../scripts/build_v2_clinical.py) matches the exact participant identifier across baseline and months 4, 8 and 12. Missing any of the four channels at a visit excludes that visit. The channels appear in this order.

- `fvc_pp` and `dlco_pp` are the study’s percentages of predicted forced vital capacity and carbon monoxide diffusing capacity. The builder ignores binary decline labels.
- `il6` and `gdf15` are peripheral blood mononuclear cell RNA signals in the deposited expression units. We average exact-symbol probes within each visit, two probes for IL6 and five for GDF15. These are transcriptional measurements. They cannot identify circulating protein levels or senescent cell counts.

The sequential complete counts are 73 at baseline, 69 through month 4, 59 through month 8 and 48 through month 12. The final split has 24 people on each side. The [earlier comparison](lung_change.md) used baseline alone and visit-specific samples. The same public series has therefore informed previous analyses. The authors’ upstream array normalization may share information across people or visits. Changes can reflect blood cell composition and assay noise.

## Mayo primary biliary cholangitis study

We use the [R survival package’s sequential data](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/pbcseq.html) as distributed in [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/survival/pbcseq.html). These 1,945 visits cover 312 randomized participants. We use the enrollment row at day zero, then the closest visit to each of days 365, 730 and 1,095 within 120 days inclusive. Windows do not overlap. Equal distances favor the earlier visit. Selection uses only the participant and day, before examining laboratory values. A missing value on the selected visit excludes the participant even if another visit in the window has more data. We require all four measurements to be finite and positive.

Channels in order are the natural log of bilirubin (`bili`), albumin on its supplied scale, the natural log of platelet count (`platelet`) and the natural log of clotting time (`protime`). Treatment, event status and follow-up duration are omitted. We treat the nominal intervals as one year even when actual dates vary.

| Completed through | Within visit windows | Also complete on all four measurements |
|---|---:|---:|
| Enrollment | 312 | 308 |
| Year 1 | 246 | 241 |
| Year 2 | 199 | 192 |
| Year 3 | 153 | 145 |

The final split has 72 people in training and 73 in testing. The source documentation notes substantial missingness near death or transplantation. Both panels condition on follow-up and complete measurements. The results therefore describe selected participants and can underrepresent severe decline.

## Split and second moments

Within each eligible cohort, sort participants by ascending SHA-256 digest of the UTF-8 string `cohort:id`, with literal cohort names `comet` and `pbc` and the unmodified source identifier. Assign the first floor-half to training and the rest to testing. No outcome value enters the ordering. This is a retrospective split of public observations. The hashes make assignment reproducible and provide no confidentiality guarantee.

For each channel, pool visits 1 and 2 across training participants. Use their mean and population standard deviation to standardize that channel at all four visits on both sides. For each person form a 17-element vector `u` with a leading one followed by four blocks of four standardized measurements in visit order. Training and test matrices separately store the mean of the outer products `u uᵀ`. Calculate at full precision, then round means, scales and matrix elements to nine decimal places. Only aggregate moments, sample counts, channel names and scales leave the builder.

The first nine coordinates are available for affine forecasting. For example, to score a prediction of the last channel at the fourth visit, put the intercept and eight input coefficients into a vector `a`, append seven zeros and then −1. With second moment matrix `M`, the mean squared error is `aᵀ M a` up to rounding. The cross-products preserve within-person relationships. They cannot recover arbitrary nonlinear errors, individual trajectories or participant-level resampling uncertainty. Test moments contain target information and must stay out of fitting.

## Forecasts and controls

The [standalone scorer](../biotwinbench/challenge/v2_moments.py) evaluates a submitted recurrence twice. Each step updates all channels simultaneously with `z_next = z + bias + A z + B (z − z_previous)`. The second step uses the first prediction as its current value. Neither step uses any true future readings. Setting the off-diagonal entries of both matrices to zero checks the same submission with cross-channel connections removed and no refitting.

The masked test separately zeros both earlier standardized readings of the channel being predicted, equivalent to substituting its pooled training mean twice. All channels then evolve together, so a masked channel can still receive information from other channels. The scorer implements this by setting the two corresponding coefficients of each composed affine forecast to zero. This is a test of information shared across measurements. It cannot show that one organ drives another.

Persistence repeats the second observation. Trend extends the first observed change once and twice. Both return zero in standardized units when masked. The ridge control fits a separate direct regression per horizon and channel from both earlier visits, with a penalty of 0.25 times the sum of squared slopes added to mean squared error. The intercept is unpenalized. Local ridge uses only the target channel’s early readings. Masked regressions omit those columns during fitting, leaving local ridge with the training target mean. Fit coefficients come only from the training matrix. The [unit tests](../tests/test_v2_moments.py) compare aggregate scores to explicit forecasts for synthetic participants and an independent coordinate-descent regression.

## Rebuild

Use Python 3.11 or newer and the standard library. Keep raw data outside the checkout. Fetch these three inputs into the same working directory.

| Filename and source | SHA-256 |
|---|---|
| [GSE132607_series_matrix.txt.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132607/matrix/GSE132607_series_matrix.txt.gz) | `a877aaa84f4c30e8e73f6548206a36432c5a4e6e82275e3f9fdbd05b4c8ff9a2` |
| [GPL15207.txt](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL15207&targ=self&form=text&view=full) | `708b367671a480bb06984c9c48db24a84acee66e917ae754d47c5ee25466bf96` |
| [pbcseq.csv](https://vincentarelbundock.github.io/Rdatasets/csv/survival/pbcseq.csv) | `03aca2f2e449c388b14ec130383654a09d91240f85f935ce364d206c8e848aed` |

The platform digest covers the tab-delimited annotation table including its header with LF endings. It excludes the changing GEO link list and the table delimiters. The other digests cover the entire downloaded file. Run from the repository root.

```sh
python3 -B scripts/build_v2_clinical.py /path/to/inputs /path/to/inputs/pbcseq.csv /path/to/output
python3 -B -m unittest discover -s tests -p 'test_v2_clinical.py'
```

The command produces `clinical_train.json` and `clinical_test.json` in the output directory.
