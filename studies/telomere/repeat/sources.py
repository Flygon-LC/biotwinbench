"""Read published labels, counts and lengths only. No sequence leaves a line buffer."""

import csv
import gzip
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "https://s3.kopah.uw.edu/dubocd/HPRC_R2_Telomere_Dubocanin_2026/"
LABELS = "quantification_of_tvr_duplications.csv"
ALIAS = "all_diploid_alias.txt"
BED = "all_telos.bed.gz"
DIGESTS = {
    LABELS: "4067cf8fa915afed4cd64fc6082caf62d3a35d3795304c139b3a82e58d566fba",
    ALIAS: "cc9c6c1b5a988a6aa070b56c09f1e4079c1a0cb6fe246d5a9a1818e71e7b20a9",
    BED: "ed0f40ae9b7ab3efaf4601bb8e376b01bea5346d8cc19deb7a17603e0096b860",
}
BATCH = "74c740ec64a973bdfc20d4d0fa377f36e3aea8a0930bdee28ac8c47b10d60315"


def fetch(folder, name, download, limit=300_000_000):
    path = folder / name
    if download and not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(BASE + name, timeout=180) as response, tmp.open("wb") as f:
                while block := response.read(1 << 20):
                    f.write(block)
                    if f.tell() > limit:
                        raise ValueError("Unexpected source size")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if name in DIGESTS and DIGESTS[name] != digest:
        raise ValueError("Changed release file")
    return digest


def labels(folder, download):
    for name in DIGESTS:
        fetch(folder, name, download)
    result = defaultdict(dict)
    with (folder / LABELS).open() as f:
        for r in csv.DictReader(f):
            if r["note"] == "ancestral":
                continue
            arm, label = r["chrom"].split(":")
            s, h = label.split("_")
            starts = [
                int(float(r[key]))
                for key in ("code_start_1", "code_end_1", "code_start_2", "code_end_2")
            ]
            if (
                (arm, h) in result[s]
                or not re.fullmatch("[a-zA-Z0-9]+", s)
                or h not in ("1", "2")
            ):
                raise ValueError("Invalid annotation")
            result[s][arm, h] = starts
    if len(result) != 31 or sum(map(len, result.values())) != 50:
        raise ValueError("Changed label counts")
    return result


def files(s):
    return [
        f"centered_reads_phred20_filtered/{tech}/{s}.telo_center.txt.gz"
        for tech in ["ont", "pb"]
    ]


def references(folder):
    aliases = {}
    with (folder / ALIAS).open("rb") as f:
        for line in f:
            name, chrom, _ = line.split()
            s, h, _ = name.decode().split("#")
            aliases[name] = s, h, chrom.decode()
    count = Counter(aliases.values())
    spans = {}
    with gzip.open(folder / BED, "rb") as f:
        for r in f:
            name, start, end, strand = r.split()
            if name not in aliases or count[aliases[name]] != 1:
                continue
            _, _, ch = aliases[name]
            if not re.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2])", ch):
                continue
            pos = int(start) if strand == b"+" else int(end) - 1
            spans[name, strand] = (pos, int(end) - int(start))
    return aliases, spans


def read(path, s, aliases, spans, raw):
    seen = Counter()
    rows = []
    with gzip.open(path, "rb") as f:
        header = next(f, b"").split()
        if not header and path.stat().st_size == 28:
            return seen, rows
        if header[9:12] != [
            b"centered_query_start",
            b"centered_query_end",
            b"query_length",
        ]:
            raise ValueError("Changed read table")
        for line in f:
            cols = line.split(b"\t", 12)
            name, pos, strand = cols[:3]
            if len(cols) != 13:
                raise ValueError("Missing columns")
            molecule = cols[6].split(b"/", 2)
            key = (
                b"/".join(molecule[:2])
                if len(molecule) == 3 and molecule[1].isdigit()
                else cols[6]
            )
            seen[key] += 1
            start, end, length = map(int, cols[9:12])
            if name not in aliases:
                if raw is not None:
                    raw[None, None].append(end)
                continue
            who, h, ch = aliases[name]
            if who != s:
                raise ValueError("Sample mismatch")
            arm = ch + ("p" if int(pos) <= 100000 else "q")
            if raw is not None:
                raw[arm, h].append(end)
            if (name, strand) not in spans or start > -2000 or end < 1000:
                continue
            center, span = spans[name, strand]
            if (
                int(pos) != center
                or end - start != length
                or (strand == b"-") != arm.endswith("p")
            ):
                raise ValueError("Inconsistent coordinates")
            rows.append((key, (arm, h), (end, length, -start, span)))
    return seen, rows


def pool(raw, keys):
    """The notebook uses all reads outside the marked set as its denominator."""
    records = []
    for h in sorted({h for _, h in keys}):
        hit = {k for k in keys if k[1] == h}
        d = np.median([v for k in hit for v in raw[k]])

        def reference(restrict, balanced, hit=hit, h=h):
            items = [
                values
                for k, values in raw.items()
                if k not in hit and (not restrict or k[1] == h) and values
            ]
            if balanced:
                return np.median([np.median(v) for v in items])
            return np.median([v for item in items for v in item])

        even = np.median([np.median(raw[k]) for k in hit])
        records.append(
            [
                (v - b, 100 * (v / b - 1))
                for v, b in [
                    (d, reference(False, False)),
                    (d, reference(True, False)),
                    (even, reference(True, True)),
                ]
            ]
        )
    return records


def assemble(s, folder, aliases, spans, marks):
    from .visibility import controls

    raw = defaultdict(list)
    a, b = [
        read(folder / file, s, aliases, spans, r)
        for file, r in zip(files(s), [raw, None], strict=True)
    ]
    seen = a[0] + b[0]
    arrays = []
    for _, items in (a, b):
        g = defaultdict(list)
        for key, k, v in items:
            if seen[key] == 1:
                g[k].append(v)
        arrays.append({k: np.asarray(v) for k, v in g.items()})
    records = []
    for (arm, h), (left, right, second, limit) in marks.items():
        pair = [(arm, h), (arm, "2" if h == "1" else "1")]
        if pair[1] in marks or any(k not in group for k in pair for group in arrays):
            continue
        (a1, a2), (b1, b2) = [[x[k] for k in pair] for x in arrays]

        def gap(x1, x2):
            return np.median(x1, axis=0) - np.median(x2, axis=0)

        u = gap(a1, a2)
        tech = np.log([len(a1), *np.median(a1[:, 1:3], axis=0)]) - np.log(
            [len(a2), *np.median(a2[:, 1:3], axis=0)]
        )

        def eligible(x, y, limit=limit):
            return min(np.sum(x[:, 0] >= limit), np.sum(y[:, 0] >= limit))

        records.append(
            {
                "controls": controls(arrays, marks, int(arm[3:-1]), limit),
                "chrom": int(arm[3:-1]),
                "p": arm.endswith("p"),
                "distance": second - left,
                "width": right - left,
                "ont": u[0],
                "target": gap(b1, b2)[0],
                "assembly": u[3],
                "tech": tech,
                "n": min(map(len, [a1, a2, b1, b2])),
                "visible": eligible(a1, a2),
                "target_visible": eligible(b1, b2),
                "med": min(np.median(a1[:, 0]), np.median(a2[:, 0])) >= limit,
            }
        )
    return pool(raw, marks), records


def load(folder, download=False):
    folder = Path(folder)
    cases = labels(folder, download)
    sample = sorted(cases)
    with ThreadPoolExecutor(3) as executor:
        digests = list(
            executor.map(
                lambda file: fetch(folder, file, download),
                [file for s in sample for file in files(s)],
            )
        )
    if sha256("".join(digests).encode()).hexdigest() != BATCH:
        raise ValueError("Changed batch of public files")
    aliases, spans = references(folder)
    raw = []
    pairs = []
    for group, s in enumerate(sample):
        original, rows = assemble(s, folder, aliases, spans, cases[s])
        raw.extend(original)
        pairs.extend({**v, "group": group} for v in rows)
    if len(raw) != 38 or not np.isfinite(raw).all():
        raise ValueError("Missing reads in comparison")
    return np.asarray(raw), {k: np.array([v[k] for v in pairs]) for k in pairs[0]}
