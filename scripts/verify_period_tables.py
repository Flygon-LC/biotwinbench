"""Re-extract and check the NCHS workbooks. Run with python -m scripts.verify_period_tables."""

import argparse
from hashlib import sha256
from io import BytesIO
from math import floor
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

from biotwinbench.simulators import adult_validation, period_tables

_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR"
_WORKBOOKS = {
    2010: ("63_07", "b11ea33ca536e801d64b1246b519b7d90d9cf7551860307f1d61317a3e97bfa4"),
    2011: ("64_11", "16afaca823d366508ed165ec76d5c2c92a2110afe7adb5a287bd04f9ffe65a83"),
    2012: ("65_08", "06d84c397ead82cdd1b6bcd5bd458621c690b8d0cb5cce91ca8f9e271e899325"),
    2013: ("66_03", "a4e9900efa7be358f09f6775b6af4c342378a696fafefa11f94a249d99f0e356"),
    2014: ("66_04", "c5692d53374a9395374b80175ce8fff6d37a8be7060f2c1f11c65c0a449054c6"),
    2015: ("67_07", "5bb6baffc0ab696020c435d14c97e312463be7458f21de1dec20fefe6c96f802"),
    2016: ("68_04", "4dbd702e40305dea7d00a2edd2df62fa9b9622987989a476911b6c6e2d4ec4f7"),
    2017: ("68_07", "a3815aab189f9070155f563ccd4d36f3c17d9bd8017e5dddd9cf3ad4adca5d43"),
    2018: ("69-12", "ff8daa6bc27f5fd139abb660e7c7e5e62e7eeafaebf9718fd592dd6aea54c7e8"),
    2019: ("70-19", "caab57162fd4bf7d498f966f0dbb816cca81de9472257da59282dbb881678ba9"),
    2020: ("71-01", "a03fc131f5518d00f655fded413b8a832dd9324e40b0cf9ed398a59742a2c405"),
    2021: ("72-12", "7ae5169a8f754c3803188f1e845872dad123caf6ddd4ea624f794196a4edc186"),
    2022: ("74-02", "04e961f8668f1e863ca5bcd53586eec4b65735c89eb1a4301361f71d35a9d0fd"),
    2023: ("74-06", "9626e4b04280b843f20ead87ae8c4d99a385fe368e836ea1ef54d897c1f7a4cf"),
    2024: ("75-05", "d9ce5588403433666c26eaf178ed7afd0cd591c65b3b08dcba2b76fcf5dcdd3c"),
}


def extract(year: int, data: bytes) -> tuple[int, ...]:
    """Read the published whole-number survivor counts, including ages 0–19 for verification."""
    if sha256(data).hexdigest() != _WORKBOOKS[year][1]:
        raise ValueError(f"{year} workbook SHA-256 mismatch")
    with ZipFile(BytesIO(data)) as z:
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        strings = ["".join(s.itertext()) for s in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
    cells = {}
    for cell in sheet.findall(".//{*}c"):
        value = cell.findtext("{*}v")
        if value is not None:
            cells[cell.get("r")] = strings[int(value)] if cell.get("t") == "s" else value

    first = 8 if year == 2010 else 4
    if cells["A1"] != f"Table 1. Life table for the total population: United States, {year}":
        raise ValueError(f"Wrong population or year in {year}")
    if cells[f"C{first - 1}"].strip() not in ("l(x)", "lx"):
        raise ValueError(f"Wrong survivor column in {year}")
    counts = []
    for age in range(101):
        row = first + age
        label = cells[f"A{row}"].replace("–", "-")
        expected = (f"{age}-{age + 1}",) if age < 100 else ("100 and older", "100 and over")
        if label not in expected:
            raise ValueError(f"Wrong age at A{row} in {year}")
        counts.append(floor(float(cells[f"C{row}"]) + 0.5))
    return tuple(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Read YEAR.xlsx locally instead of downloading")
    args = parser.parse_args()
    if tuple(_WORKBOOKS) != period_tables.YEARS:
        raise ValueError("Years differ between the bundled data and pinned workbooks")
    for year, (issue, _) in _WORKBOOKS.items():
        if args.directory:
            data = (args.directory / f"{year}.xlsx").read_bytes()
        else:
            with urlopen(f"{_BASE}/{issue}/Table01.xlsx", timeout=30) as response:
                data = response.read()
        counts = extract(year, data)
        if counts[20:] != period_tables._COUNTS[year]:
            raise ValueError(f"Adult counts disagree in {year}")
        if year == 2019 and counts != adult_validation._TRAINING_SURVIVORS:
            raise ValueError("2019 childhood counts disagree")
        digest = sha256(",".join(map(str, counts[20:])).encode("ascii")).hexdigest()
        print(year, digest)


if __name__ == "__main__":
    main()
