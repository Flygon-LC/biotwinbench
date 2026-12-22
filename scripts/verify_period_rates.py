"""Cross-check two NCHS data tables per year. Only this maintainer script needs pypdf."""

import argparse
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from pypdf import PdfReader

from biotwinbench.simulators.period_rates import YEARS, rates

# PDF stem, page of the Figure 3 data table, first reported year and SHA-256.
_TABLES = (
    ("db395-tables-508", 3, 2018, "c71177eb7d85e537a4417c38b5e1b53939defc42323e0f0b6ab3653ae6f2e0bb"),
    ("db427-tables", 3, 2019, "147d2fb8444611ba29ebaeb593fc8a7150d326ee1fb962d6ee17f6c5ed464fde"),
    ("db456-tables", 3, 2020, "73e7c33dcbe908b0c97bf3dc34bbb487cf8953a227d33c93ee439ebe4cbef753"),
    ("db492-tables", 3, 2021, "f57a270767572b5db6a8fd1ae862b4c0ce989545ed3952cb167313e9d7fc4260"),
    ("db521", 10, 2022, "8bcc81dd4b38e3ddf7bdfdeaaf3f9f39903cb634839cd5339a0e2e21f1681ecb"),
    ("db548", 11, 2023, "ac70ceeded4d46f46195f50a5dc76c30cb99504dd6ef530a5c278b99f136c005"),
    ("db581", 11, 2024, "0bc4fb0e08508fe70a8ec9795f97316aa861fb1bc69aa3d4116e7ec6a67955ea"),
)


def extract(stem, page, first, data):
    text = PdfReader(BytesIO(data)).pages[page - 1].extract_text()
    # Several older PDFs map the decimal point and dot leaders to a backspace.
    text = " ".join(text.replace("\x08", ".").replace(",", "").split())
    if "Data table for Figure 3" not in text or f"United States {first} and {first + 1}" not in text:
        raise ValueError(f"Unexpected table or years in {stem}")
    for age in range(15, 86, 10):
        label = f"{age}–{age + 9}" if age < 85 else "85 and (?:older|over)"
        matches = re.findall(rf"\b{label}[. ]+\d+ (\d+\.\d) \d+ (\d+\.\d)\b", text)
        if len(matches) != 1:
            raise ValueError(f"Missing or duplicate row for age {age} in {stem}")
        left, right = matches[0]
        if stem == "db548":
            # The eight 2024 rates in scope each carry a leading superscript 2.
            if not right.startswith("2"):
                raise ValueError("Expected the significance marker in the 2024 column")
            right = right[1:]
        for year, value in ((first, left), (first + 1, right)):
            if year in YEARS:
                yield year, age, float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Use local PDFs with the original filenames")
    args = parser.parse_args()
    verified = {(year, age): [] for year in YEARS for age in range(15, 86, 10)}
    for stem, page, first, digest in _TABLES:
        if args.directory:
            data = (args.directory / f"{stem}.pdf").read_bytes()
        else:
            with urlopen(f"https://www.cdc.gov/nchs/data/databriefs/{stem}.pdf", timeout=30) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {stem}")
        for year, age, value in extract(stem, page, first, data):
            verified[year, age].append(value)
    for (year, age), values in verified.items():
        if values != [rates(year)[age]] * 2:
            raise ValueError(f"Sources disagree or incomplete at {year}, age {age}")
    encoded = ",".join(f"{values[0]:.1f}" for values in verified.values()).encode("ascii")
    print(f"Verified {len(verified)} rates twice. SHA-256 {sha256(encoded).hexdigest()}")


if __name__ == "__main__":
    main()
