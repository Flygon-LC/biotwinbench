"""Read public summary tables and digitize group distributions in Figure 5."""

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {
    "41586_2022_5072_MOESM4_ESM.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9402440.1/41586_2022_5072_MOESM4_ESM.xlsx",
        "4c7a17ca2fafad28e6228c20466a715039f56c8d667194adab20c8713d5db451",
    ),
    "PMC12283406.1.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC12283406.1/PMC12283406.1.pdf",
        "21a5a6c1dedb361f5258098eb90c2616d0b9c43e924953d85798b27862acc90f",
    ),
    "cml.csv": (
        "https://raw.githubusercontent.com/nangalialab/CML/099112553558356593f025a453319ab8f36775dc/data/per_sample_statistics.n834.csv",
        "213abc739c698127e2504c53c4407667c769d8ac59a2bc54107677789b22a975",
    ),
    "lymph.tsv": (
        "https://raw.githubusercontent.com/machadoheather/lymphocyte_somatic_mutation/97ca0dcb0b75ab36324d95438e608a0c3ae60dde/02_mutation_burden_analysis/colonyinfo_telo_AX001_KX001_KX002_KX003_TX001_TX002_CB001.txt",
        "4361d14bd48ae2e7c09eff081190355d3929e709a17283c05f0f0b07e8dcbb8a",
    ),
}


def verify(folder, download):
    for file, (url, digest) in FILES.items():
        path = folder / file
        if download and not path.exists():
            with urlopen(url, timeout=90) as source:
                content = source.read(7_000_000)
            if sha256(content).hexdigest() != digest:
                raise ValueError("Unexpected source")
            folder.mkdir(mode=0o700, exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(content)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed public input")


def plots(path):
    import pymupdf

    with pymupdf.open(path) as doc:
        page = doc[8]
        words = page.get_text("words")
        drawings = page.get_drawings()
    both = []
    for top, bottom, step, low, high in [
        (250, 337, 2.49, 10, 26),
        (403, 473, 2.13, 2000, 6000),
    ]:
        boxes = [
            d["rect"]
            for d in drawings
            if top < d["rect"].y0 < top + 6
            and 50 < d["rect"].width < 55
            and d["rect"].height > 60
        ]
        centers = sorted((r.x0 + r.x1) / 2 for r in boxes)
        if len(centers) != 8:
            raise ValueError("Changed panels")
        headings = sorted(
            (x, s)
            for x, y, _, _, s, *_ in words
            if top - 12 < y < top and s.startswith("PID")
        )
        if (
            len(headings) != 8
            or len({s for _, s in headings}) != 7
            or headings[2][1] != headings[3][1]
        ):
            raise ValueError("Check paired visits")
        points = [
            d["rect"]
            for d in drawings
            if d["type"] == "fs"
            and abs(d["rect"].width - step) < 0.01
            and abs(d["rect"].height - step) < 0.01
            and top < d["rect"].y0 < bottom
        ]
        if len(points) != 686:
            raise ValueError("Missing markers")
        labels = [
            ((x + x2) / 2, s.lower())
            for x, y, x2, _, s, *_ in words
            if bottom - 2 < y < bottom + 48
            and s.lower() in {"clade", "ppm1d", "tet2", "dnmt3a", "tp53", "n.d."}
        ]
        if len(labels) != 34:
            raise ValueError("Missing labels")
        grid = sorted(
            {
                round(d["rect"].y0, 2)
                for d in drawings
                if top < d["rect"].y0 < bottom
                and 50 < d["rect"].width < 55
                and d["rect"].height < 0.001
                and d["rect"].x0 < 90
            }
        )
        levels = np.arange(low, high + 1, 2 if low == 10 else 1000)
        ticks = np.array(
            [
                min(grid, key=lambda a: abs(a - y))
                for y in np.linspace(
                    334.33 if low == 10 else 465.04,
                    256.78 if low == 10 else 413.23,
                    len(levels),
                )
            ]
        )
        if np.ptp(np.diff(ticks)) > 0.025:
            raise ValueError("Changed y scaling")
        slope, offset = np.polyfit(ticks, levels, 1)
        groups = defaultdict(list)
        for p in points:
            x, y = (p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2
            px, label = min(labels, key=lambda z: abs(x - z[0]))
            if abs(px - x) > 3:
                raise ValueError("Misaligned group")
            index = int(np.argmin(abs(np.asarray(centers) - x)))
            groups[(index, px, label)].append(slope * y + offset)
        both.append([(i, k, np.asarray(v)) for (i, _, k), v in sorted(groups.items())])
    # Match panels and clades in positional order only. Colony identities are unknown.
    pairs = defaultdict(list)
    for (i, k, rate), (j, l, length) in zip(*both, strict=True):
        if (
            (i, k, len(rate)) != (j, l, len(length))
            or min(rate) <= 0
            or min(length) <= 0
        ):
            raise ValueError("Incompatible groups")
        pairs[i].append((k, rate, length, np.ones(len(rate))))
    if [len(v) for v in pairs.values()] != [6, 5, 2, 5, 5, 4, 3, 4]:
        raise ValueError("Check group counts")
    return [(i if i <= 2 else i - 1, v) for i, v in pairs.items()]


def tables(folder, cml):
    grouped = defaultdict(lambda: defaultdict(list))
    with (folder / ("cml.csv" if cml else "lymph.tsv")).open() as f:
        rows = list(csv.DictReader(f, delimiter="," if cml else "\t"))
    if len(rows) != (834 if cml else 717):
        raise ValueError("Changed table")
    for row in rows:
        if cml:
            key = row["Patient"], row["age_at_sample_exact"]
            label = "BCR::ABL1" in row["driver3"]
            names = "nsub_adj", "Length", "Seq.X"
        else:
            key = row["Donor"], row["Tissue"]
            label = row["Cell.type2"]
            names = "Nmut_adj_as", "Telomere", "meandp"
        grouped[key][label].append([float(row[c]) for c in names])
    people = {}
    out = []
    for (person, _), groups in grouped.items():
        clades = [
            (k, *np.array(values).T) for k, values in groups.items() if len(values) >= 3
        ]
        if len(clades) > 1:
            out.append((people.setdefault(person, len(people)), clades))
    return out


def load(folder, download=False):
    verify(folder, download)
    return {
        "transplant": plots(folder / "PMC12283406.1.pdf"),
        "immune": tables(folder, False),
        "cml": tables(folder, True),
    }
