"""Only published numerical source tables. No family reconstruction or sequence reads."""

import io
import re
from dataclasses import dataclass
from zipfile import ZipFile

from studies.telomere.tissues.sources import verify

FILES = {
    "trio-source.zip": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip",
        "4c0fff39330c04708053a0f3717c18b5f08dbede48e7042443930d9c393ef75d",
    ),
    "pedigree-table.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC12746033.1/media-2.xlsx",
        "808fe2c7a8e5be4d98366be678835cb2099e4f4edef76bfa296cbb326af01c9a",
    ),
}


@dataclass(frozen=True)
class Pathway:
    number: int
    side: str
    origin: str
    first: float | None
    second: float | None
    third: float | None

    @property
    def arm(self):
        return f"chr{self.number}{self.side}"


def sheet(source, name):
    import openpyxl

    book = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        return list(book[name].values)
    finally:
        book.close()


def lineage(rows):
    if tuple(rows[2][1:5]) != ("chrEnd.hap", "gen1", "gen2", "gen3"):
        raise ValueError("Unexpected table 27")
    paths = []
    for row in rows[3:]:
        parsed = re.fullmatch(r"G([MF])-PAN\d+\.chr(\d+|X)\.([pq])\.hap\d+", row[1])
        if not parsed:
            raise ValueError("Invalid label")
        origin, n, side = parsed.groups()
        if n == "X":
            continue
        values = [None if x == "NA" else float(x) for x in row[2:5]]
        if any(x is not None and not (0 < x < 1e6) for x in values):
            raise ValueError("Invalid length")
        paths.append(
            Pathway(int(n), side, "mother" if origin == "M" else "father", *values)
        )
    if len({t.arm for t in paths}) != len(paths):
        raise ValueError("Duplicate arm")
    return paths


def load(folder, download=False):
    folder = verify(folder, download, FILES)
    with ZipFile(folder / "trio-source.zip") as z:
        table = sheet(io.BytesIO(z.read("sfig4_source_data.xlsx")), "sfig4f")
    if table[0] != (
        "chr_arm",
        "child_allele_tl",
        "parent_allele_tl",
        "parent_age",
        "child_age",
        "parent_origin",
    ):
        raise ValueError("Unexpected trio table")
    training = [(a, r, p, c) for a, c, p, _, _, r in table[1:]]
    paths = lineage(
        sheet(folder / "pedigree-table.xlsx", "ST27 Telomere Lengths Per Chrom")
    )
    if len(training) != 1571 or len(paths) != 44:
        raise ValueError("Unexpected source counts")
    return training, paths
