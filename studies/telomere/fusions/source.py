"""Read only public processed supplements. Do not write joined records."""

from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import openpyxl

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "4_ESM.xlsx": (
        "PMC10762111.1/41467_2023_44287_MOESM4_ESM.xlsx",
        "a66bd2f6d78b90d08f23507f8d6527ff97b5b0790799dcb44736d7721729d192",
    ),
    "6_ESM.zip": (
        "PMC10762111.1/41467_2023_44287_MOESM6_ESM.zip",
        "8fe81ff46ceb13f97da0f2e0a9789cdd0d337b9d52c66b87ca0c8dc4f7ba88a7",
    ),
    "reply.xlsx": (
        "PMC7946925.1/41467_2021_21796_MOESM2_ESM.xlsx",
        "b0127afd8c5af96609aeff7f902eb6d249a98b4aa5ee5c5e4d6c9c0c97cfb489",
    ),
}


def fetch(cache, name, download):
    path = cache / name
    url, digest = FILES[name]
    if path.is_file():
        raw = path.read_bytes()
    elif download:
        with urlopen(
            url if url.startswith("https://") else BASE + url, timeout=60
        ) as f:
            raw = f.read(4_000_000)
    else:
        raise FileNotFoundError(name)
    if sha256(raw).hexdigest() != digest:
        raise ValueError(name)
    if not path.exists():
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    return BytesIO(raw)


def rows(data, sheet):
    wb = openpyxl.load_workbook(data, data_only=True, read_only=True)
    try:
        return list(wb[sheet].values)[1:]
    finally:
        wb.close()


def key(rows, index):
    d = {r[index]: r for r in rows}
    if None in d or len(d) != len(rows):
        raise ValueError("ambiguous sample")
    return d


def read(cache, download=False):
    def get(name):
        return fetch(cache, name, download)

    samples = rows(get("4_ESM.xlsx"), "Supplementary Data 1")
    reply = key(rows(get("reply.xlsx"), "Tabelle1"), 1)
    with ZipFile(get("6_ESM.zip")) as archive:

        def fig(n, s):
            return rows(
                BytesIO(archive.read(f"Source_data/Figure{n}.SourceData.xlsx")), s
            )

        cca = fig(2, "Figure2C")
        gbm = fig(4, "FigureEF")

    def spec(label):
        return key([r for r in samples if r[12] == "PCAWG" and r[9] == label], 8)

    tumors = spec("Tumour")
    pairs = {}
    for k, s, n in [
        ("blood", "Normal (blood)", 1604),
        ("tissue", "Normal (matched tissue)", 427),
    ]:
        block = spec(s)
        if len(block) != n or not block.keys() <= tumors.keys():
            raise ValueError(s)
        pairs[k] = [(tumors[i], block[i]) for i in sorted(block)]
    seen = set()
    assay = []
    for sample, donor, h, _, _, label, orient, rate in cca:
        t = tumors[donor]
        r = reply[donor]
        j = {"Inward": 5, "Outward": 6}[orient]
        if (sample, h, label, rate) != (t[0], t[11], r[-1], t[j]) or (donor, j) in seen:
            raise ValueError("inconsistent fusion or assay")
        seen.add((donor, j))
        if j == 5:
            assay.append((t, r, int({"ALT +ve": 1, "ALT -ve": 0}[label])))
    if len(seen) != 190 or len(assay) != 95 or len({x[0] for x in seen}) != 95:
        raise ValueError("assay count")
    extra = {}
    for sample, t, dataset, l, v in gbm:
        if dataset == "GBM-Newly_sequenced":
            row = extra.setdefault(sample, {})
            if (t, l) in row:
                raise ValueError("duplicate GBM measurement")
            row[t, l] = v
    if len(extra) != 8 or any(len(row) != 6 for row in extra.values()):
        raise ValueError("GBM count")
    return samples, pairs, assay, list(extra.values())


FILES.update(
    {
        "41467_2019_13824_MOESM3_ESM.xlsx": (
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC7002710.1/41467_2019_13824_MOESM3_ESM.xlsx",
            "2f8df7587bda93f12caa1a1020bdeb52240e80e7a88b855d764dad2fd3b99f68",
        ),
        "pcawg_donor_clinical_August2016_v9_sp": (
            "https://pcawg.xenahubs.net/download/pcawg_donor_clinical_August2016_v9_sp",
            "61d8b6df21f3caa33649eb513717d744777bad4ec3c551c705b9fe6b47b55594",
        ),
        "project_code_sp": (
            "https://pcawg.xenahubs.net/download/project_code_sp",
            "5488328e6b3a15bf3bf7acbc421898ad0b5bc228034313af174cdb051f96a798",
        ),
    }
)


def extend(cache, download=False):
    import csv

    def table(name):
        reader = csv.reader(
            fetch(cache, name, download).read().decode().splitlines(), delimiter="\t"
        )
        next(reader)
        return {k: r[1] for k, r in key(list(reader), 0).items()}

    patients = table("pcawg_donor_clinical_August2016_v9_sp")
    projects = table("project_code_sp")
    wb = openpyxl.load_workbook(
        fetch(cache, "41467_2019_13824_MOESM3_ESM.xlsx", download),
        data_only=True,
        read_only=True,
    )
    try:
        rows = [r for r in list(wb.active.values)[1:] if r[0]]
    finally:
        wb.close()
    out = {patients[r[0]]: (projects[r[0]], r) for r in rows}
    if len(out) != len(rows):
        raise ValueError("multiple tumors for a donor")
    return out
