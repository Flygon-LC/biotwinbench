"""Independent standard-library metadata join, starting from the archived run ID."""

import csv
import gzip
import re
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def audit(folder):
    with (
        ZipFile(folder / "sup.zip") as arch,
        ZipFile(BytesIO(arch.read("Supplementary Table 7_Hsieh_.xlsx"))) as tab,
    ):
        strings = [
            "".join(x.itertext())
            for x in ET.fromstring(tab.read("xl/sharedStrings.xml"))
        ]
        records = ET.fromstring(tab.read("xl/worksheets/sheet1.xml")).findall(
            ".//{*}row"
        )
    exp = {}
    for file in ["316573.tsv", "498531.tsv", "454681.tsv"]:
        with (folder / file).open() as t:
            for r in csv.DictReader(t, delimiter="\t"):
                exp[r["run_accession"]] = r["experiment_accession"]
    by_exp = {}
    for name in ("79636", "121827", "113957-GPL16791", "113957-GPL18573"):
        with gzip.open(folder / f"GSE{name}_series_matrix.txt.gz", "rt") as t:
            rows = [
                r
                for r in csv.reader(t, delimiter="\t")
                if r and r[0].startswith("!Sample_")
            ]
        headers, *cols = zip(*rows, strict=True)
        for col in cols:
            (accession,) = [
                re.search("SRX[0-9]+", v)[0]
                for v in col
                if "SRX" in v and "sra?term=" in v
            ]
            by_exp[accession] = (
                col[headers.index("!Sample_geo_accession")],
                col[headers.index("!Sample_source_name_ch1")],
                col,
            )
    counts = Counter()
    participants = set()
    for row in records:
        d = {}
        for e in row.findall("{*}c"):
            v = e.findtext("{*}v")
            if v is not None:
                d[e.attrib["r"][0]] = strings[int(v)] if e.get("t") == "s" else v
        if d.get("E") != "Healthy" or not d.get("F", "").startswith(
            ("Blood", "Fibroblast")
        ):
            continue
        gsm, source, col = by_exp[exp[d["B"]]]
        age = int(float(d["C"]))
        if gsm != d["A"] or f"age: {age}" not in col:
            raise ValueError("Accession or age mismatch")
        if d["F"] == "Fibroblast":
            counts["skin"] += 1
        elif source == "human induced pluripotent stem cells":
            counts["iPSC older" if age >= 60 else "iPSC below 60"] += 1
        elif source == "PBMC":
            counts["sorted older" if age >= 60 else "sorted below 60"] += 1
            (subject,) = [s for s in col if s.startswith("participantid: ")]
            participants.add(subject)
        else:
            raise ValueError("Unknown sample source")
    if (
        counts
        != {"skin": 132, "iPSC older": 23, "iPSC below 60": 27, "sorted below 60": 172}
        or len(participants) != 29
    ):
        raise ValueError("Unexpected group counts")
    return dict(counts)


if __name__ == "__main__":
    print(audit(Path(sys.argv[1])))
