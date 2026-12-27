"""Read the public HPRC tables in a private cache. Emit only paired summaries in memory."""

import gzip
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

BASE = "https://s3.kopah.uw.edu/dubocd/HPRC_R2_Telomere_Dubocanin_2026/"
SHORT = "centered_reads_phred20_filtered/pb/"
OTHER = {
    "nanopore": "centered_reads_phred20_filtered/ont/",
    "fiber": "centered_reads_fiberseq/",
}
HEAD = [
    b"chrom",
    b"centering_position",
    b"strand",
    b"subset_sequence",
    b"reference_start",
    b"reference_end",
    b"query_name",
    b"RG",
    b"HP",
    b"centered_query_start",
    b"centered_query_end",
    b"query_length",
]


def fetch(folder, download):
    manifest = json.loads(Path(__file__).with_name("sources.json").read_text())

    def get(item):
        name, digest = item
        p = folder / name
        if p.resolve().is_relative_to(folder.resolve()) is False:
            raise ValueError("Path outside cache")
        if not p.exists() and download:
            p.parent.mkdir(exist_ok=True, parents=True)
            with urlopen(BASE + name, timeout=240) as f:
                raw = f.read()
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Source change")
            p.write_bytes(raw)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Digest mismatch")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, manifest.items()))
    return sorted(manifest)


def index(folder):
    alias = {}
    for row in (folder / "all_diploid_alias.txt").read_text().splitlines():
        name, arm, _ = row.split()
        match = re.fullmatch(r"chr([1-9]|1[0-9]|2[0-2])", arm)
        if not match:
            continue
        sample, hap, _ = name.split("#")
        alias[name.encode()] = (sample, hap, int(match[1]))
    unique = Counter(alias.values())
    index = {}
    with gzip.open(folder / "all_telos.bed.gz", "rb") as fp:
        for row in fp:
            name, start, end, strand = row.split()
            if name not in alias or unique[alias[name]] != 1:
                continue
            sample, hap, chrom = alias[name]
            if hap not in ("1", "2"):
                continue
            center = int(start) if strand == b"+" else int(end) - 1
            index[name, strand] = (
                sample,
                int(hap),
                chrom,
                center,
                int(end) - int(start),
            )
    return index


def molecule(name):
    # Collapse any PacBio subread suffix to its instrument run and well.
    fields = name.split(b"/")
    return b"/".join(fields[:2]) if len(fields) > 2 and fields[1].isdigit() else name


def summarize_rows(path, index):
    sample = path.name.split(".")[0]
    seen = Counter()
    items = []
    with gzip.open(path, "rb") as fp:
        header = next(fp, b"").strip().split(b"\t")
        if header == [b""] and path.stat().st_size == 28:
            return seen, items
        if header[:12] != HEAD or header[-1] != b"query_sequence":
            raise ValueError("Unexpected columns")
        for line in fp:
            parts = line.rstrip(b"\r\n").split(b"\t")
            if len(parts) not in (21, 22):
                raise ValueError("Unexpected field count")
            read = molecule(parts[6])
            seen[read] += 1
            key = parts[0], parts[2]
            if key not in index:
                continue
            who, hap, chrom, center, assembled = index[key]
            if who != sample or int(parts[1]) != center:
                raise ValueError("Boundary mismatch")
            start, end, length = map(int, parts[9:12])
            seq = parts[-1]
            if length != len(seq) or end - start != length:
                raise ValueError("Length mismatch")
            if start > -2000 or end < 1000:
                continue
            # Same reference orientation in both strands of the centered files.
            proximal = 1 - seq[-start : 1000 - start].count(b"TTAGGG") * 6 / 1000
            total = 6 * seq.count(b"TTAGGG")
            distal = 6 * seq[1500 - start :].count(b"TTAGGG")
            items.append(
                (
                    read,
                    (chrom, parts[2], hap),
                    [end, length, -start, proximal, total, distal, assembled],
                )
            )
    return seen, items


def matched(path, other, index):
    aa, a = summarize_rows(path, index)
    bb, b = summarize_rows(other, index)
    seen = aa + bb

    def group(items):
        d = defaultdict(list)
        for k, arm, summary in items:
            if seen[k] == 1:
                d[arm].append(summary)
        return {k: np.asarray(v) for k, v in d.items()}

    return group(a), group(b), len(aa.keys() & bb.keys())


def load(folder, download=False):
    files = fetch(folder, download)
    idx = index(folder)
    out = {}
    for panel, prefix in OTHER.items():
        target = [f for f in files if f.startswith(prefix)]
        pairs = [
            (
                folder / SHORT / (Path(f).name.split(".")[0] + ".telo_center.txt.gz"),
                folder / f,
            )
            for f in target
        ]
        out[panel] = [matched(a, b, idx) for a, b in pairs]
    return out
