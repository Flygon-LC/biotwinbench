"""Rebuild donor-weighted aggregate crypt measurements. See spec/v2_crypt.md."""

import argparse
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

SHA256 = "03dbf30bf847e00cd5f96183db1618fd29259c08f9c84fbe98ffcb03aa672bd7"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
COLUMNS = {
    "A": "sample",
    "C": "individual",
    "D": "age",
    "F": "germline_mutation",
    "G": "sample_type",
    "L": "SBStotal",
    "N": "IDtotal",
    "R": "telomere_content",
}
GROUPS = ("POLE L424V", "POLD1 S478N")
# (people, crypts) by variant, younger group first, then older group.
EXPECTED = {
    "POLE L424V": ((4, 40), (3, 25)),
    "POLD1 S478N": ((2, 12), (2, 15)),
    "POLD1 L474P": ((1, 8), (0, 0)),
    "POLD1 D316N": ((0, 0), (1, 9)),
}


def _rows(data):
    """Resolve sparse cells by column letter in the pinned Supplementary Table 2."""
    with ZipFile(io.BytesIO(data)) as book:
        strings = [
            "".join(item.itertext())
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")).findall(
                NS + "si"
            )
        ]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet2.xml"))
    for row in sheet.find(NS + "sheetData"):
        index = int(row.attrib["r"])
        if index < 3:
            continue
        fields = {}
        for cell in row.findall(NS + "c"):
            key = cell.attrib["r"].rstrip("0123456789")
            if key in COLUMNS:
                value = cell.findtext(NS + "v")
                fields[key] = strings[int(value)] if cell.get("t") == "s" else value
        if index == 3:
            if fields != COLUMNS:
                raise ValueError("Unexpected crypt columns")
        elif fields.get("G") == "intestinal crypt":
            yield fields


def _aggregate(rows):
    samples = set()
    people = {}
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        sample, person, variant = row["A"], row["C"], row["F"]
        if not sample or sample in samples or not person:
            raise ValueError("Missing ID or duplicate crypt")
        samples.add(sample)
        age, sbs, indel, content = (int(row[k]) for k in "DLNR")
        if age <= 0 or min(sbs, indel, content) < 0:
            raise ValueError("Invalid crypt measurement")
        if people.setdefault(person, (age, variant)) != (age, variant):
            raise ValueError("Inconsistent donor age or group")
        groups[variant, age >= 55][person].append((age, sbs, indel, content))

    def counts(group):
        return len(group), sum(map(len, group.values()))

    inventory = {
        variant: tuple(counts(groups[variant, older]) for older in (False, True))
        for variant in {v for _, v in people.values()}
    }
    if inventory != EXPECTED:
        raise ValueError("Unexpected donor or crypt counts")

    def summarize(group):
        # A person contributing many crypts still carries just one vote.
        means = [
            tuple(map(fmean, zip(*values, strict=True))) for values in group.values()
        ]
        result = {
            key: round(fmean(values), 6)
            for key, values in zip(
                ("age", "sbs", "indel", "content"), zip(*means), strict=True
            )
        }
        result["donors"], result["crypts"] = counts(group)
        return result

    return {
        split: [summarize(groups[variant, older]) for variant in GROUPS]
        for older, split in ((False, "train"), (True, "test"))
    }


def build(path: Path) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Robinson workbook SHA-256")
    return _aggregate(_rows(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument(
        "--out", type=Path, help="Write aggregate JSON here instead of stdout"
    )
    args = parser.parse_args()
    report = json.dumps(build(args.workbook), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
