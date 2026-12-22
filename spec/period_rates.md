# U.S. all-cause death rates by age group

[The offline series](../biotwinbench/simulators/period_rates.py) preserves the national rates in the Figure 3 data tables from NCHS Data Briefs, *Mortality in the United States*. The National Center for Health Statistics compiles death certificates from all 50 states and the District of Columbia through the National Vital Statistics System. Each number gives deaths from all causes during the year per 100,000 people in the age group, using the estimated midyear population.

```python
from biotwinbench.simulators.period_rates import YEARS, rates

assert YEARS == (2019, 2020, 2021, 2022, 2023, 2024)
assert rates(2024)[15] == 66.9
assert rates(2024)[85] == 13834.0
```

The keys in each fresh dictionary are the lower age endpoints, from 15 through 85 in steps of ten years. The first seven groups span 15–24 through 75–84. The last includes everyone aged 85 and older. The values retain the published precision of one decimal place. They are group rates. They cannot be read directly as individual annual death probabilities or as values for a single exact age.

## Sources and overlapping reports

| Rate years | NCHS Data Brief | Publication date | Figure 3 data table |
|---|---|---|---|
| 2019 and 2020 | [427](https://www.cdc.gov/nchs/products/databriefs/db427.htm) | [December 22, 2021](https://stacks.cdc.gov/view/cdc/112079) | [Supplement, page 3](https://www.cdc.gov/nchs/data/databriefs/db427-tables.pdf#page=3) |
| 2021 and 2022 | [492](https://www.cdc.gov/nchs/products/databriefs/db492.htm) | [December 21, 2023](https://stacks.cdc.gov/view/cdc/135850), current report dated March 2024 | [Supplement, page 3](https://www.cdc.gov/nchs/data/databriefs/db492-tables.pdf#page=3) |
| 2023 and 2024 | [548](https://www.cdc.gov/nchs/products/databriefs/db548.htm) | January 29, 2026 | [Report, page 11](https://www.cdc.gov/nchs/data/databriefs/db548.pdf#page=11) |

**All 48 rates match the adjacent releases at published precision.** The second checks use [395, page 3](https://www.cdc.gov/nchs/data/databriefs/db395-tables-508.pdf#page=3) for 2019, [456, page 3](https://www.cdc.gov/nchs/data/databriefs/db456-tables.pdf#page=3) for 2020 and 2021, [521, page 10](https://www.cdc.gov/nchs/data/databriefs/db521.pdf#page=10) for 2022 and 2023, and [581, page 11](https://www.cdc.gov/nchs/data/databriefs/db581.pdf#page=11) for 2024. These are overlapping publications of the same national statistics. In particular, the 2024 cross-check uses only the earlier column of Brief 581, published December 17, 2026.

The population estimates warrant care. [Brief 427](https://www.cdc.gov/nchs/products/databriefs/db427.htm) identifies the 2010 census as the basis for both 2019 and 2020. [Brief 456](https://www.cdc.gov/nchs/products/databriefs/db456.htm) describes the estimates for 2020 and 2021 as consistent with the 2020 census, yet repeats all eight 2020 rates exactly. The [2020 life table, page 55](https://www.cdc.gov/nchs/data/nvsr/nvsr71/nvsr71-01.pdf#page=55) specifies the 2010 census. The [final 2021 life table, page 11](https://www.cdc.gov/nchs/data/nvsr/nvsr72/nvsr72-12.pdf#page=11) and [final 2021 death report, page 3](https://www.cdc.gov/nchs/data/nvsr/nvsr73/nvsr73-08.pdf#page=3) describe the Census Bureau's blended population base. Briefs 492, 521 and 548 continue to describe that base for 2022–2024. We preserve the printed values without attempting to harmonize the denominators. Changes around 2020–2021 can reflect changes in the estimates as well as mortality.

## Limits of a same-year comparison

The [period life tables](period_tables.md) share mortality records and population estimates with these rates. The life tables also use additional inputs, including [Medicare data at ages 66–99](https://www.cdc.gov/nchs/data/nvsr/nvsr75/nvsr75-05.pdf#page=2). The youngest group here includes ages below 20, and the oldest extends beyond 100. Each rate reflects the distribution of people across ages within its group. The rates alone do not uniquely determine annual survival at every age. Comparing a reconstruction with the same year's table measures agreement between related summaries. It cannot establish independent predictive performance. The rates were published after the year they describe.

## Reproduction

Read the two **Rate** columns of the Figure 3 data table, skipping the adjacent death counts and the two groups below age 15. Preserve the one decimal place and remove thousands separators. In Brief 548, the superscript 2 on the 2024 rates indicates statistical significance. The [HTML table](https://www.cdc.gov/nchs/products/databriefs/db548.htm) makes this distinction explicit.

The [verification script](../scripts/verify_period_rates.py) checks seven pinned PDF SHA-256 digests before extracting any rates from the corresponding documents. It compares the two printed values for each cell with the offline series. Only this optional script requires `pypdf`. From the repository root, use

```sh
uv run --no-project --with pypdf==7.4.2 python -m scripts.verify_period_rates
python3 -m unittest discover -s tests -p test_period_rates.py
```

Pass `--directory /path/to/pdfs` to the script to read downloaded PDFs under their original filenames. [The offline tests](../tests/test_period_rates.py) pin the SHA-256 of the 48 values in ascending year and then age order, formatted to one decimal place and joined by commas as ASCII with no spaces or trailing newline. The module and tests require only the Python standard library. CDC/NCHS makes these source reports available free of charge. Attribution implies no government endorsement.
