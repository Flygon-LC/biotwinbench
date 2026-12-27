"""Load frozen HPRC assay panels and the authors' pairwise summary. No identifiers in reports."""

import gzip
import re
import xml.etree.ElementTree as et
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from . import sources as s

PAIR = "pairwise_all_arms.csv.gz"
SHA = "e59378bd5917b2f72159014fd6aabc5f61006fe0255590af6e6fbd20f81ba812"
BATCH = "c13eccc577336381e1a330d966d4bf71a1e603a56db844ca391bf6a92ba25b31"
FIBER = "centered_reads_fiberseq/"
ONT = "centered_reads_phred20_filtered/ont/"


def panels(folder, download):
    index = {}
    for prefix, suffix, n in [
        (ONT, ".telo_center.txt.gz", 51),
        (FIBER, ".telo.center.v2.tsv.gz", 22),
    ]:
        if download:
            base, sub = s.BASE.rstrip("/").rsplit("/", 1)
            with urlopen(
                base + "/?prefix=" + sub + "/" + prefix, timeout=60
            ) as response:
                root = et.fromstring(response.read(1 << 20))
            names = [
                Path(v.findtext("{*}Key")).name for v in root.findall("{*}Contents")
            ]
        else:
            names = [p.name for p in (folder / prefix).glob("*" + suffix)]
        if len(names) != n or any(
            not re.fullmatch(r"[A-Za-z0-9]+" + re.escape(suffix), name)
            for name in names
        ):
            raise ValueError("Changed target inventory")
        for filename in sorted(names):
            sample = filename.split(".")[0]
            if sample in index:
                raise ValueError("Sample in both panels")
            index[sample] = [prefix + filename, s.files(sample)[1]]
    with ThreadPoolExecutor(3) as executor:
        digests = list(
            executor.map(
                lambda name: s.fetch(folder, name, download),
                [name for pair in index.values() for name in pair],
            )
        )
    if sha256("".join(digests).encode()).hexdigest() != BATCH:
        raise ValueError("Changed read tables")
    return index


def observations(folder, aliases, spans, test):
    out = {}
    for sample, pair in test.items():
        a, b = [s.read(folder / p, sample, aliases, spans, None) for p in pair]
        count = a[0] + b[0]
        groups = []
        for _, rows in [a, b]:
            d = defaultdict(list)
            for name, k, v in rows:
                if count[name] == 1:
                    d[k].append(v[0])
            groups.append({k for k, v in d.items() if len(v) >= 5})
            if len(groups) == 1:
                values = {
                    k: np.log1p(np.quantile(v, 0.75))
                    for k, v in d.items()
                    if len(v) >= 5
                }
        kept = groups[0] & groups[1]
        for arm, h in kept:
            if h == "1" and (arm, "2") in kept:
                out[arm.encode(), sample.encode()] = values[arm, "1"] - values[arm, "2"]
    return out


def matrices(folder, aliases, spans, test, observed):
    # Use both scores only when all four pairings between two samples are defined.
    lengths = {}
    by_arm = defaultdict(set)
    for (name, strand), (_, span) in spans.items():
        sample, h, chrom = aliases[name]
        if h not in ("1", "2") or (
            strand == b"-" and chrom in ("chr13", "chr14", "chr15", "chr21", "chr22")
        ):
            continue
        arm = chrom.encode() + (b"p" if strand == b"-" else b"q")
        lengths[arm, sample.encode(), h] = np.log1p(span)
        by_arm[arm].add(sample.encode())
    names = sorted(set.union(*by_arm.values()))
    ids = {sample: i for i, sample in enumerate(names)}
    status = np.array(
        [
            0
            if k.decode() not in test
            else (1 if test[k.decode()][0].startswith(ONT) else 2)
            for k in names
        ]
    )
    ydata = {}
    mats = {}
    codes = {}
    for arm, samples in sorted(by_arm.items()):
        samples = sorted(
            k for k in samples if (arm, k, "1") in lengths and (arm, k, "2") in lengths
        )
        y = np.array([lengths[arm, k, "1"] - lengths[arm, k, "2"] for k in samples])
        q = np.array([observed.get((arm, k), np.nan) for k in samples])
        ydata[arm] = (np.array([ids[k] for k in samples], int), y, q)
        mats[arm] = np.full(
            (2, 2 * len(samples), 2 * len(samples)), np.nan, dtype=np.float32
        )
        for i, k in enumerate(samples):
            for h in (b"1", b"2"):
                codes[arm, k + b"_" + h] = 2 * i + int(h) - 1
    with gzip.open(folder / PAIR, "rb") as f:
        header = next(f).split(b",")
        if (header[8], header[14]) != (b"sim_t200", b"sim_t500"):
            raise ValueError("Changed score columns")
        for line in f:
            row = line.split(b",", 15)
            arm = row[0]
            i = codes.get((arm, row[3]))
            j = codes.get((arm, row[4]))
            if i is None or j is None or i // 2 == j // 2:
                continue
            if any(x not in (b"", b"nan") for x in (row[8], row[14])):
                if (row[1], b"-" if arm.endswith(b"p") else b"+") not in spans or (
                    row[2],
                    b"-" if arm.endswith(b"p") else b"+",
                ) not in spans:
                    raise ValueError("Changed mapping")
                v = [float(x or b"nan") for x in (row[8], row[14])]
                mats[arm][:, i, j] = mats[arm][:, j, i] = v
    return status, [(ydata[k], mats[k]) for k in sorted(mats)]


def load(folder, download=False):
    folder = Path(folder)
    for file in (s.ALIAS, s.BED):
        s.fetch(folder, file, download)
    path = folder / PAIR
    if download and not path.exists():
        s.fetch(folder, PAIR, download, limit=550000000)
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Changed similarity matrix")
    test = panels(folder, download)
    aliases, spans = s.references(folder)
    observed = observations(folder, aliases, spans, test)
    return matrices(folder, aliases, spans, test, observed)
