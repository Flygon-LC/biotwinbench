# Adult survival comparison

The default adult model substantially overestimates survival at older ages. Conditional on reaching age 20, the model gives 52.48% survival to 90. The U.S. 2023 period life table gives 25.25%. Agreement near age 65 conceals this later divergence.

## Scope and measurement

The reference is the total U.S. population in [Arias, Xu and Kochanek, *United States Life Tables, 2023*, Table 1, pp. 14–15](https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-06.pdf#page=14), National Center for Health Statistics, National Vital Statistics Reports 74(6), July 15, 2025, [DOI 10.15620/cdc/174591](https://doi.org/10.15620/cdc/174591). The authors construct a hypothetical population experiencing the age-specific mortality rates of 2023 throughout life. Its survivor counts do not follow actual individuals over time.

The simulator's annual survival curve starts at 1 at age 20. We therefore divide each published survivor count at exact age *x* by the count at age 20, 98,901. For example, survival to age 80 is 57,812 / 98,901. The final row of the source table gives the number reaching 100. It supplies no survival values for higher ages.

We compare the curve to that reference at every integer age from 21 through 100. The shared starting value is excluded. The signed error is model minus reference. Each age gets equal weight. Errors in the returned report are probability differences. Multiply by 100 for percentage points.

| Exact age | Period table | Default model | Difference in percentage points |
|---:|---:|---:|---:|
| 40 | 97.05% | 94.25% | −2.79 |
| 65 | 84.03% | 83.70% | −0.33 |
| 80 | 58.45% | 70.75% | +12.29 |
| 90 | 25.25% | 52.48% | +27.22 |
| 94 | 12.32% | 42.65% | +30.33 |
| 100 | 2.01% | 26.80% | +24.78 |

Across all 80 ages the default model has a mean absolute error of 8.44 percentage points and a signed mean error of +5.90 points. The largest absolute error is 30.33 points at age 94. Calculations precede display rounding.

## Earlier period for calibration

The training series comes from [Arias and Xu, *United States Life Tables, 2019*, Table 1, pp. 10–11](https://www.cdc.gov/nchs/data/nvsr/nvsr70/nvsr70-19.pdf#page=10), National Center for Health Statistics, National Vital Statistics Reports 70(19), March 22, 2022, [DOI 10.15620/cdc:113096](https://doi.org/10.15620/cdc:113096). It uses the same total U.S. population definition. The 2019 report states its public-domain status on [page 59](https://www.cdc.gov/nchs/data/nvsr/nvsr70/nvsr70-19.pdf#page=59).

- `training_child_survival()` returns survival from live birth for ages 0 through 20. It divides each count by 100,000.
- `training_survival()` returns survival conditional on age 20 for ages 20 through 100. It divides each count by 98,975.
- To express the adult probabilities relative to live births, multiply each by the childhood probability at age 20, 0.98975. This conversion includes no information on prenatal survival.

Simply reusing the 2019 conditional curve for 2023 gives a mean absolute error of **0.47 percentage points**, with the largest gap of 0.89 points at age 73. This table-only comparison provides context for any correction based on the 2019 series. Matching the earlier table by design cannot establish the accuracy of the organ mechanisms.

## Reproduce offline

```python
from biotwinbench.simulators.adult_validation import training_survival, validation_report
from biotwinbench.simulators.lifecourse import simulate

baseline = validation_report()
previous_period = validation_report([
    {"age": age, "survival": p} for age, p in training_survival().items()
])
for name, arm in simulate().items():
    result = validation_report(arm["adult"]["trajectory"])
    print(name, result["mean_absolute_error"])
```

The no-argument call runs the unmodified `wildtype_human_aging` protocol. Passing a trajectory compares that curve directly. It must contain contiguous annual records from age 20 through 100 with nonincreasing survival probabilities and an age-20 value of 1. Later rows and the model's single sampled death age do not enter this comparison.

The 2023 table is reserved for comparison. The training functions use only 2019 data. Both tables are public and come from the same statistical system. The 2023 comparison was inspected during development, so a prospective claim would require a new, unseen evaluation population. The synthetic model represents six causes of death and omits some hazards represented in population mortality. Its scenarios do not reproduce the mix of life histories in the U.S. population. The 80 ages are correlated points on a single curve. This comparison cannot establish individual predictive accuracy, causal effects or clinical benefit.

## Source verification

The 2023 report labels its contents public domain on [page 63](https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-06.pdf#page=63). The [offline module](../biotwinbench/simulators/adult_validation.py) includes the 81 integer 2023 counts from column `l_x`. Each matched the rounded value in the [official spreadsheet](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/74-06/Table01.xlsx). All 101 counts for 2019 matched the corresponding [2019 workbook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/70-19/Table01.xlsx) and published table as well. The PDF and workbook are separate formats of the same underlying data.

| Artifact | SHA-256 |
|---|---|
| 2023 report PDF | `9a5c7736f3911342dd4d1be8af6581277df5b08795738d1749e512ffd8eaf108` |
| 2023 Table01.xlsx | `9626e4b04280b843f20ead87ae8c4d99a385fe368e836ea1ef54d897c1f7a4cf` |
| 2023 counts, ages 20–100 | `b5ca2ae7a8621230796eeb10aa3f730c9865ee14b9fa9e1d0a148e6e61937832` |
| 2019 report PDF | `67f184149bd6b9b386a377a56a345a2237eeeab359313261f529a232a7d7fbe1` |
| 2019 Table01.xlsx | `caab57162fd4bf7d498f966f0dbb816cca81de9472257da59282dbb881678ba9` |
| 2019 counts, ages 0–100 | `d9932b7410afbb28059f3b60c3c8d67a1cd97be153fa858c60a1d80941216fe7` |

Both counts digests use comma-separated integers in ASCII without a final newline. To check the extracts, save the 2019 workbook as `Table01-2019.xlsx` and the 2023 workbook as `Table01.xlsx`.

```python
from hashlib import sha256
from math import floor
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from biotwinbench.simulators.adult_validation import _SURVIVORS, _TRAINING_SURVIVORS

for filename, first, expected in (
    ("Table01-2019.xlsx", 4, _TRAINING_SURVIVORS),
    ("Table01.xlsx", 24, _SURVIVORS),
):
    path = Path(filename)
    print(filename, sha256(path.read_bytes()).hexdigest())
    with ZipFile(path) as book:
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    cells = {c.get("r"): c.findtext("{*}v") for c in sheet.findall(".//{*}c")}
    counts = tuple(floor(float(cells[f"C{i}"]) + 0.5) for i in range(first, 105))
    assert counts == expected
    print(sha256(",".join(map(str, counts)).encode("ascii")).hexdigest())
```
