# U.S. period survival at ages 20–100

[The offline module](../biotwinbench/simulators/period_tables.py) returns the proportion reaching each exact age, conditional on reaching age 20. It covers every year from 2010 through 2024. A period life table applies the age-specific mortality rates of one calendar year to a hypothetical population over its whole life. This gives a population comparison only. It cannot establish individual survival prospects or the validity of a simulated mechanism.

```python
from biotwinbench.simulators.period_tables import YEARS, survival

curve = survival(2024)
assert curve[20] == 1
assert curve[80] == 58997 / 98950
```

Each call returns a fresh dictionary with 81 integer keys in ascending order. Supply an integer in `YEARS`. Missing years raise `ValueError`. The open interval beginning at age 100 supplies a count reaching 100. No older ages are inferred.

## Source reports

All data come from the National Center for Health Statistics, National Vital Statistics System, *United States Life Tables*, Table 1 for the total U.S. population. The links below open the two pages of Table 1 in each *National Vital Statistics Reports* issue and the corresponding official workbook. Each report identifies its contents as public domain on the last page. The source materials are available free of charge from [CDC/NCHS](https://www.cdc.gov/nchs/nvss/life-expectancy.htm). BioTwinBench computes the conditional probabilities. Use of these data implies no endorsement by the U.S. government.

| Period year | Report date | Volume, issue and pages | Table 1 workbook |
|---:|---|---|---|
| 2010 | 2014-11-06 | [63(7), pp. 9–10](https://www.cdc.gov/nchs/data/nvsr/nvsr63/nvsr63_07.pdf#page=9) | [2010 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/63_07/Table01.xlsx) |
| 2011 | 2015-09-22 | [64(11), pp. 9–10](https://www.cdc.gov/nchs/data/nvsr/nvsr64/nvsr64_11.pdf#page=9) | [2011 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/64_11/Table01.xlsx) |
| 2012 | 2016-11-28 | [65(8), pp. 10–11](https://www.cdc.gov/nchs/data/nvsr/nvsr65/nvsr65_08.pdf#page=10) | [2012 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/65_08/Table01.xlsx) |
| 2013 | 2017-04-11 | [66(3), pp. 9–10](https://www.cdc.gov/nchs/data/nvsr/nvsr66/nvsr66_03.pdf#page=9) | [2013 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/66_03/Table01.xlsx) |
| 2014 | 2017-08-14 | [66(4), pp. 9–10](https://www.cdc.gov/nchs/data/nvsr/nvsr66/nvsr66_04.pdf#page=9) | [2014 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/66_04/Table01.xlsx) |
| 2015 | 2018-11-13 | [67(7), pp. 9–10](https://www.cdc.gov/nchs/data/nvsr/nvsr67/nvsr67_07-508.pdf#page=9) | [2015 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/67_07/Table01.xlsx) |
| 2016 | 2019-05-07 | [68(4), pp. 10–11](https://www.cdc.gov/nchs/data/nvsr/nvsr68/nvsr68_04-508.pdf#page=10) | [2016 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/68_04/Table01.xlsx) |
| 2017 | 2019-06-24 | [68(7), pp. 10–11](https://www.cdc.gov/nchs/data/nvsr/nvsr68/nvsr68_07-508.pdf#page=10) | [2017 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/68_07/Table01.xlsx) |
| 2018 | 2020-11-17 | [69(12), pp. 10–11](https://www.cdc.gov/nchs/data/nvsr/nvsr69/nvsr69-12-508.pdf#page=10) | [2018 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/69-12/Table01.xlsx) |
| 2019 | 2022-03-22 | [70(19), pp. 10–11](https://www.cdc.gov/nchs/data/nvsr/nvsr70/nvsr70-19.pdf#page=10) | [2019 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/70-19/Table01.xlsx) |
| 2020 | 2022-08-08 | [71(1), pp. 15–16](https://www.cdc.gov/nchs/data/nvsr/nvsr71/nvsr71-01.pdf#page=15) | [2020 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/71-01/Table01.xlsx) |
| 2021 | 2023-11-07 | [72(12), pp. 14–15](https://www.cdc.gov/nchs/data/nvsr/nvsr72/nvsr72-12.pdf#page=14) | [2021 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/72-12/Table01.xlsx) |
| 2022 | 2025-04-08 | [74(2), pp. 14–15](https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-02.pdf#page=14) | [2022 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/74-02/Table01.xlsx) |
| 2023 | 2025-07-15 | [74(6), pp. 14–15](https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-06.pdf#page=14) | [2023 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/74-06/Table01.xlsx) |
| 2024 | 2026-08-25 | [75(5), pp. 14–15](https://www.cdc.gov/nchs/data/nvsr/nvsr75/nvsr75-05.pdf#page=14) | [2024 XLSX](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/75-05/Table01.xlsx) |

The [2010 report](https://www.cdc.gov/nchs/data/nvsr/nvsr63/nvsr63_07.pdf#page=1) is the corrected edition currently served by NCHS. The [2024 release](https://stacks.cdc.gov/view/cdc/252458) contains complete period life tables based on final mortality data.

**Period year and publication date serve different purposes.** A calculation that uses the 2019 table to compare with 2020 or 2021 orders the periods chronologically. The 2019 report came out in March 2022, after both periods ended. A forecast restricted to information available at a historical date would have to enforce report availability and account for subsequent revisions. All these tables are public and were inspected during collection. Adjacent ages within a curve are correlated, and all years use the same national statistical system.

## Which report was available?

`RELEASED` maps each included period year to its report date in ISO format. For 2017 the [report cover](https://www.cdc.gov/nchs/data/nvsr/nvsr68/nvsr68_07-508.pdf#page=1) and [NCHS index](https://www.cdc.gov/nchs/nvss/life-expectancy.htm) agree on June 24, 2019. We use that date despite a 2020 date in the [CDC Stacks catalog](https://stacks.cdc.gov/view/cdc/231877).

| January 1 cutoff | Latest period published strictly before cutoff | Report date |
|---:|---:|---|
| 2018 | 2014 | 2017-08-14 |
| 2019 | 2015 | 2018-11-13 |
| 2020 | 2017 | 2019-06-24 |
| 2021 | 2018 | 2020-11-17 |
| 2022 | 2018 | 2020-11-17 |
| 2023 | 2020 | 2022-08-08 |
| 2024 | 2021 | 2023-11-07 |
| 2025 | 2021 | 2023-11-07 |
| 2026 | 2023 | 2025-07-15 |
| 2027 (as of December 22, 2026) | 2024 | 2026-08-25 |

These dates refer to complete national tables. Provisional estimates, state tables and the [grouped death rates](period_rates.md) are separate publications. The check uses current copies of the listed reports. It does not reconstruct the exact files hosted on each historical cutoff date.

## Extraction and checks

1. Read the first worksheet of the linked `Table01.xlsx`. Verify the year and total population in A1 and the age labels in column A. Use column C, labeled `l(x)` or `lx`, for survivors at exact ages. Trim surrounding whitespace in the header because the 2011 workbook includes a leading space. The adult range is C28:C108 in 2010 and C24:C104 in the other workbooks.
2. Round each nonnegative value to the nearest integer, with halves rounded up. For example, 98,801.5 at age 22 in 2024 prints as 98,802. Divide each printed count by the printed count at age 20 for that year. This preserves the convention in [the original adult comparison](adult_validation.md).
3. Check against the first count after the probability of death on each printed Table 1 row. In preparing the extracts we compared all 101 rows from birth through age 100 in each PDF against its rounded workbook. All 1,515 rows agreed. The two formats are copies of the same source. The stored [2019 and 2023 counts](../biotwinbench/simulators/adult_validation.py) matched and are reused directly.
4. For each period, encode the 81 integers for ages 20–100 as comma-separated ASCII in ascending age order, without spaces or a final newline. [Offline tests](../tests/test_period_tables.py) pin a SHA-256 digest for each such sequence.

Run the [verification script](../scripts/verify_period_tables.py) from the repository root to fetch all fifteen workbooks. It checks the SHA-256 of every workbook before reading its cells, compares the resulting integers to the bundled data, and prints the adult count digests. It also checks ages 0–19 in the 2019 training series.

```sh
python3 -m scripts.verify_period_tables
python3 -m unittest discover -s tests -p test_period_tables.py
```

To verify from local copies, save the workbooks as `2010.xlsx`, `2014.xlsx` and so on in one directory, then run `python3 -m scripts.verify_period_tables --directory /path/to/copies`. The verification script uses only the standard library. Simulation and tests do not download data.

### Report file checksums

The following SHA-256 values identify the exact PDF editions checked during collection. The verification script pins the workbook bytes separately.

| Period year | PDF SHA-256 |
|---:|---|
| 2010 | `cc1742f6d5153a874c96ece6de964e2c0ded287e1ffe9a89e9880442bc8577c8` |
| 2011 | `06f33f9b7312c3e8ced14086a25b58eb241bbd42488e978f987ec0e4c01979cd` |
| 2012 | `24e2f808f90b4ed3fbce35c02f52a935054b5ea2c4836d9fd7aa0581d4f8363d` |
| 2013 | `6786dab6e8bf2fd2982d4e22027ee26bb65e21b4d562ac05746ac18a1a833514` |
| 2014 | `9c54d80d3ff6b8dd25f81d02874af43b31e0b5045edc36d14dfc86c87cf35e45` |
| 2015 | `0dba73241c2ac4199ee8f64723c875eae21f047a3983f72a84fad96b4a179059` |
| 2016 | `360cae0ff7906ed0bd650b41f99b8a8738202e88de4dfb0cf024332185babd36` |
| 2017 | `8667b2b96cb1d801f969d907c8e999f575d39d4debcad1aabb008879abfe8aab` |
| 2018 | `9d7e1e0a5139053cad251e4fac8c47d7e316a2707d622d7b5a2b32fce2107480` |
| 2019 | `67f184149bd6b9b386a377a56a345a2237eeeab359313261f529a232a7d7fbe1` |
| 2020 | `2a71657d2849481d00c2bb92a81bd1f9e7cc5c3a9a270172d1191d214b08adb6` |
| 2021 | `f8aa394521fce65bfa6aa7a31516ab8b5247d6c918810597be27881ea5ee5875` |
| 2022 | `3312964360b9a33663be89248f7e75c39e99f895dd04ca86659115fe1a318421` |
| 2023 | `9a5c7736f3911342dd4d1be8af6581277df5b08795738d1749e512ffd8eaf108` |
| 2024 | `43e24a1f249f017fcc505a601eb5738f0797506e35b67c4722c91791777d8842` |
