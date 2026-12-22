"""Rebuild the observed challenge extracts from published processed tables.

Only this maintainer tool needs network access, pypdf and pyreadr. See spec/observed.md.
"""

import argparse
import csv
import hashlib
import math
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

OUTPUT = Path(__file__).resolve().parents[1] / "biotwinbench/challenge/data/__init__.py"
EBI = "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/929/E-MTAB-3929/Files/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
ASSEMBLY = "GCF_009914755.1_T2T-CHM13v2.0"
FILES = {
    "sdrf.txt": (
        EBI + "E-MTAB-3929.sdrf.txt",
        "f9484c3141391e5dd6a54dd97f60c8f6800ff3d0b2b825a8c9ddce8eb33296e4",
    ),
    "counts.txt": (
        EBI + "counts.txt",
        "2e39a0f400b91b1058d6eca5a32dbf6c33a60c3eb41611c1e650183a0d96b35e",
    ),
    "chm13.txt": (
        f"https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/009/914/755/{ASSEMBLY}/{ASSEMBLY}_assembly_report.txt",
        "f4ce48c1e49139f21b7194501ecc19969d51d37291b7d4a8379da57afe2d9863",
    ),
    "maps.xml": (
        PMC + "PMC3599818.1/PMC3599818.1.xml",
        "ca3a46b2895993bc13f15029edf130a3261f4dd7d10ae5e552b15a31cf4f428c",
    ),
    "table8.pdf": (
        PMC + "PMC3164683.1/pgen.1002251.s008.pdf",
        "77703bdfb3d16addebaffcbf0c068f07e93ff4233188498f20d0c6c629204308",
    ),
    "werner.zip": (
        "https://zenodo.org/api/records/13774727/files/gillislab/cross_mammal_xci-v1.0.zip/content",
        "df96aa8db64b9bdd106a38832d85570dc2f3271245d0c56c3330600268289229",
    ),
}
GENES = (
    "ACTB ALDOA ATP5B B2M CDH1 CLDN4 EEF1A1 ENO1 EPCAM FASN GAPDH HMGB1 "
    "HSP90AA1 KRT8 KRT18 LDHA MCM2 MKI67 PCNA RPLP0 TJP1 TUBB VIM YWHAZ"
).split()
TISSUES = [
    "Adipose - Subcutaneous", "Artery - Tibial", "Esophagus - Mucosa", "Muscle - Skeletal",
    "Nerve - Tibial", "Skin - Not Sun Exposed (Suprapubic)", "Skin - Sun Exposed (Lower leg)", "Thyroid",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(cache):
    for name, (url, digest) in FILES.items():
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=120) as response, tempfile.TemporaryFile() as blob:
                shutil.copyfileobj(response, blob)
                blob.seek(0)
                require(hashlib.file_digest(blob, "sha256").hexdigest() == digest, f"Changed source {name}")
                blob.seek(0)
                with path.open("xb") as out:
                    shutil.copyfileobj(blob, out)
        with path.open("rb") as blob:
            require(hashlib.file_digest(blob, "sha256").hexdigest() == digest, f"Bad cached file {name}")


def order(key):
    return hashlib.sha256(key.encode()).digest()


def embryos(cache):
    groups, days, seen = defaultdict(list), {}, set()
    with (cache / "sdrf.txt").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            embryo = row["Characteristics[individual]"]
            cell = row["Source Name"]
            day = int(row["Characteristics[developmental stage]"].removeprefix("embryonic day "))
            require(embryo and cell not in seen and days.setdefault(embryo, day) == day, "Ambiguous sample")
            groups[embryo].append(cell)
            seen.add(cell)
    require(len(groups) == 88 and len(seen) == 1529, "Unexpected study size")
    panel = {}
    with (cache / "counts.txt").open() as f:
        reader = csv.reader(f, delimiter="\t")
        cells = next(reader)[1:]
        require(len(cells) == len(seen) and set(cells) == seen, "Sample join failed")
        index = {cell: i for i, cell in enumerate(cells)}
        totals = [0] * len(cells)
        for gene, *data in reader:
            counts = list(map(int, data))
            totals = [x + y for x, y in zip(totals, counts, strict=True)]
            if gene in GENES:
                require(gene not in panel, "Repeated gene symbol")
                panel[gene] = counts
    require(min(totals) > 0 and set(panel) == set(GENES), "Incomplete expression panel")

    def pool(ids):
        require(len(ids) >= 3, "Insufficient cells")
        scale = 1e6 / sum(totals[i] for i in ids)
        return [round(math.log1p(scale * sum(panel[g][i] for i in ids)), 5) for g in GENES]

    rows = []
    for embryo in sorted(groups, key=order):
        ids = [index[cell] for cell in sorted(groups[embryo], key=order)]
        if len(ids) >= 6:
            rows.append([days[embryo], pool(ids[::2]), pool(ids[1::2])])
    require(len(rows) == 79, "Unexpected embryo count")
    return rows


def chromosomes(cache):
    from pypdf import PdfReader

    autosomes = set(range(1, 23))
    lengths, maps, age = {}, {}, {}
    with (cache / "chm13.txt").open() as f:
        for row in csv.reader(f, delimiter="\t"):
            if row[0].isdigit():
                lengths[int(row[0])] = int(row[8])
    table = ET.parse(cache / "maps.xml").find(".//table-wrap[@id='T2']")
    for tr in table.findall(".//tbody/tr"):
        chrom, male, female, _ = [cell.text for cell in tr.findall("td")]
        if chrom.isdigit():
            # Table 2 prints the male chr9 entry as "125.53.".
            maps[int(chrom)] = (float(male.removesuffix(".") if chrom == "9" else male), float(female))
    for line in PdfReader(cache / "table8.pdf").pages[0].extract_text().splitlines():
        if line.startswith("Chr "):
            _, chrom, a, b, _, _, c, d, _, _ = line.split()
            age[int(chrom)] = tuple(map(float, (a, b, c, d)))
    require(lengths.keys() == maps.keys() == age.keys() == autosomes, "Incomplete chromosome join")
    return [[i, lengths[i], *maps[i], *age[i]] for i in sorted(autosomes)]


def xci(cache):
    import pyreadr

    key = "human_skew_and_stats_df"
    member = "gillislab-cross_mammal_xci-a44576c/R/data_for_plots/all_x_and_auto_skew_and_stats_df.Rdata"
    with ZipFile(cache / "werner.zip") as archive, tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "stats.Rdata"
        path.write_bytes(archive.read(member))
        frame = pyreadr.read_r(str(path), use_objects=[key])[key]
    require(len(frame) == 5046 and frame.donor.nunique() == 334, "Unexpected source size")
    blood = "Whole Blood"
    samples = defaultdict(list)
    for row in frame.itertuples():
        if row.num_snps >= 10 and row.tissue in [blood, *TISSUES]:
            require(0.5 <= row.skew <= 1 and row.donor, "Missing XCI estimate or donor")
            samples[row.donor, row.tissue].append(row.skew)
    means = {k: round(1e6 * fmean(v)) for k, v in samples.items()}
    donors = sorted([d for d, tissue in means if tissue == blood], key=order)
    require(len(donors) == len(set(donors)) == 231, "Ambiguous donor assignment")
    blocks = []
    matched = set()
    for i in range(8):
        # Slice the one global donor order. Never repartition independently for each tissue.
        block = donors[i::8]
        contributors = {d for d in block if any((d, tissue) in means for tissue in TISSUES)}
        require(matched.isdisjoint(contributors), "Donor crosses blocks")
        matched.update(contributors)
        rows = []
        for tissue in TISSUES:
            pairs = [(means[d, blood], means[d, tissue]) for d in block if (d, tissue) in means]
            require(len(pairs) >= 10, "Small donor group")
            x, y = zip(*pairs)
            rows.append([len(pairs), sum(x), sum(y), sum(a*a for a in x),
                         sum(a*b for a, b in pairs), sum(b*b for b in y)])
        blocks.append(rows)
    require(len(matched) == 203 and sum(row[0] for block in blocks for row in block) == 1079,
            "Unexpected donor or pair count")
    return blocks


def render(cache):
    # Plain Python literals keep the data inside standard setuptools wheels.
    lines = [
        '"""Generated by scripts/prepare_observed.py. See spec/observed.md for provenance and changes.',
        '',
        'Petropoulos et al. E-MTAB-3929 (https://www.ebi.ac.uk/about/terms-of-use/).',
        'T2T Consortium GCF_009914755.1. Bleazard et al. doi:10.1186/1471-2156-14-19',
        '(https://creativecommons.org/licenses/by/2.0/). Hussin et al. doi:10.1371/journal.pgen.1002251',
        'and Werner et al. doi:10.5281/zenodo.13774727 (https://creativecommons.org/licenses/by/4.0/).',
        '"""', '',
    ]
    for key, rows in [("GENES", GENES), ("EMBRYOS", embryos(cache)), ("CHROMOSOMES", chromosomes(cache)),
                      ("TISSUES", TISSUES), ("XCI_BLOCKS", xci(cache))]:
        lines.append(f"{key} = [")
        lines.extend(f"    {row!r}," for row in rows)
        lines.extend(["]", ""])
    return "\n".join(lines).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Keep source files outside the repository for rechecks")
    parser.add_argument("--check", action="store_true", help="Verify the extract without writing it")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        cache.mkdir(exist_ok=True, parents=True)
        fetch(cache)
        result = render(cache)
        if args.check:
            require(result == OUTPUT.read_bytes(), "Extract differs from the pinned sources")
        else:
            OUTPUT.write_bytes(result)
        print(OUTPUT, hashlib.sha256(result).hexdigest())


if __name__ == "__main__":
    main()
