"""Read pinned public maps and compute local assay aggregates. Never export molecules."""

import gzip
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from studies.telomere.boundary.sources import BASE, HEAD, SHORT, index, molecule

from . import assembly

HERE = Path(__file__).parent
FIBER = "centered_reads_fiberseq/"
HG = "pedigree/HG002.hg38_telos.to_hg002.F2308.center.txt.gz"
BED = "hg002/hg002v1.1.telo_overlapping_msps.bed"
WIDTH = 250


def fetch(folder, download):
    manifest = json.loads((HERE / "sources.json").read_text())

    def get(item):
        key, digest = item
        p = folder / key
        if not p.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Cache escape")
        if download and not p.exists():
            url = assembly.BASE + key[3:] if key.startswith("v11.") else BASE + key
            with urlopen(url, timeout=180) as r:
                data = r.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError("Content changed")
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(data)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Input mismatch")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, manifest.items()))
    ends = assembly.segments(folder, download)
    if {k + "-" + s: v[2] for (k, s), v in ends.items()} != json.loads(
        (HERE / "ends.json").read_text()
    ):
        raise ValueError("Reference mismatch")
    return sorted(x for x in manifest if x.startswith(FIBER)), ends


def track(seq, offset):
    s = seq[offset - 12 : offset + 1012]
    intact = np.zeros(len(s), bool)
    inside = intact.copy()
    for m in re.finditer(b"(?:TTAGGG)+", s):
        intact[m.start() : m.end()] = True
        if m.end() - m.start() >= 18:
            inside[m.start() + 6 : m.end() - 6] = True
    return intact[12:1012], inside[12:1012]


def content(seq, offset):
    return np.array(
        [
            [seq[j : j + WIDTH].count(nt) / WIDTH for nt in (b"A", b"C", b"T")]
            for j in range(offset, offset + 1000, WIDTH)
        ]
    )


# Prespecified dictionary from the genome-wide background rate tables.
MOTIFS = b"TTAGGG TTGGGG TGAGGG TTCGGG GTAGGG CTAGGG TTAAGG GTTGGG TCAGGG TTAGAG GTTAAG".split()
ENCODE = bytes.maketrans(b"ACGT", bytes(range(4)))


def order(seq, offset):
    windows = [seq[i : i + 250] for i in range(offset, offset + 1000, 250)]
    a = np.frombuffer(b"".join(windows).translate(ENCODE), dtype=np.uint8).reshape(
        4, 250
    )
    valid = (a[:, :-1] < 4) & (a[:, 1:] < 4)
    ids = 4 * a[:, :-1] + a[:, 1:]
    di = [np.bincount(x[keep], minlength=16) / 249 for x, keep in zip(ids, valid)]
    return np.column_stack([di, [[s.count(m) for m in MOTIFS] for s in windows]])


def profile(seq, offset, span, assembled):
    intact, _ = track(seq, offset)
    return np.column_stack(
        [
            1 - intact.reshape(4, -1).mean(1),
            content(seq, offset),
            np.tile([len(seq), offset, span, assembled], (4, 1)),
            order(seq, offset),
        ]
    )


def integers(data):
    return (
        np.fromstring(data.rstrip(b","), sep=",", dtype=np.int64)
        if data
        else np.array([], int)
    )


def coverage(start, end):
    left = WIDTH * np.arange(4)[:, None]
    if len(end) != len(start) or (end < start).any():
        raise ValueError("Invalid patches")
    if (end[:-1] > start[1:]).any():
        order = np.argsort(start)
        end = end[order]
        start = start[order].copy()
        start[1:] = np.maximum(start[1:], np.maximum.accumulate(end)[:-1])
    return (
        np.maximum(0, np.minimum(left + WIDTH, end) - np.maximum(start, left)).sum(
            axis=1
        )
        / WIDTH
    )


def recover(seq, offset, positions):
    a = np.frombuffer(seq, dtype="S1")
    hits = []
    for shift in [0, -1]:
        ix = positions + offset + shift
        valid = (ix >= 0) & (ix < len(seq))
        bases = a[ix[valid]]
        for nt in [b"A", b"T"]:
            use = bases == nt
            hits.append(
                (use.sum() / len(positions), ix[valid][use] - offset, nt, shift)
            )
    return max(hits, key=lambda match: match[0])


def cyclic_variance(labels, mask):
    """Exact variance of the mean over all rotations in callable-site order."""
    if mask.sum() < 10:
        return np.nan
    if mask.all() or not labels.any():
        return 0.0
    kept = np.correlate(
        np.r_[labels, labels[:-1]].astype(float), mask.astype(float), "valid"
    )
    return np.var(kept / mask.sum())


def fiber(seq, offset, r, distance=0):
    if len(seq) < 15000 or len(integers(r[16])) < 10:
        return
    pos = integers(r[12])
    if len(pos) < 100:
        return
    match, ix, nt, _shift = recover(seq, offset, pos)
    if match < 0.99:
        return
    ix = ix - distance
    offset += distance
    ix = ix[(ix >= 0) & (ix < 1000)]
    marked = np.zeros(1000, bool)
    marked[ix] = True
    candidates = np.frombuffer(seq[offset : offset + 1000], dtype="S1") == nt
    intact, core = track(seq, offset)

    def rate(sel):
        n = sel.reshape(4, -1).sum(1)
        return np.divide(
            (marked & sel).reshape(4, -1).sum(1),
            n,
            out=np.full(4, np.nan),
            where=n >= 10,
        )

    patch = coverage(integers(r[18]) - distance, integers(r[19]) - distance)
    circular = [
        cyclic_variance(m[c], k[c])
        for m, k, c in zip(
            marked.reshape(4, -1), core.reshape(4, -1), candidates.reshape(4, -1)
        )
    ]
    return np.column_stack(
        [
            rate(candidates),
            rate(candidates & core),
            patch,
            content(seq, offset),
            np.full(4, nt == b"A"),
            1 - intact.reshape(4, -1).mean(1),
            candidates.reshape(4, -1).sum(1),
            (candidates & core).reshape(4, -1).sum(1),
            circular,
        ]
    )


def collect(path, idx=None, target=False, distance=0):
    reference = idx is None
    sample = path.name.split(".")[0]
    seen = Counter()
    values = []
    with gzip.open(path, "rb") as fp:
        header = next(fp, b"").strip().split(b"\t")
        if header == [b""] and path.stat().st_size == 28:
            return seen, values
        if header[:12] != HEAD or header[-1] != b"query_sequence":
            raise ValueError("Wrong header")
        for line in fp:
            t = line.rstrip(b"\r\n").split(b"\t")
            read = molecule(t[6])
            seen[read] += 1
            if reference:
                arm = re.fullmatch(rb"chr(\d+)_(MATERNAL|PATERNAL)", t[0])
                if not arm:
                    continue
                chrom, hap, span = int(arm[1]), 1 if arm[2] == b"PATERNAL" else 2, 0
            else:
                if (t[0], t[2]) not in idx:
                    continue
                who, hap, chrom, center, span = idx[t[0], t[2]]
                if who != sample or center != int(t[1]):
                    raise ValueError("Boundary changed")
            start, end, length = map(int, t[9:12])
            if end - start != length or length != len(t[-1]):
                raise ValueError("Read mismatch")
            if start > -2000 or end < 1000 + distance:
                continue
            result = (
                fiber(t[-1], -start, t, distance)
                if target
                else profile(t[-1], distance - start, end, span)
            )
            if result is not None:
                values.append((read, (chrom, t[2], hap), result))
    return seen, values


def unique(counter, values):
    out = defaultdict(list)
    for read, k, result in values:
        if counter[read] == 1:
            out[k].append(result)
    return {k: np.array(v) for k, v in out.items()}


def outside(folder, ends, penalty, distance=0):
    anchor = assembly.anchors(ends, penalty)
    patches = defaultdict(list)
    with (folder / BED).open("rb") as h:
        for row in h:
            parts = row.split()
            ctg = parts[0].decode()
            start, end = map(int, parts[1:3])
            label = re.fullmatch(r"chr(\d+)_(MATERNAL|PATERNAL)", ctg)
            if not label:
                continue
            arm = "p" if start < 1000000 else "q"
            if (ctg, arm) not in anchor:
                continue
            center = anchor[ctg, arm]
            if start > center - (
                1000 + distance if arm == "p" else 0
            ) or end < center + (1000 + distance if arm == "q" else 0):
                continue
            x = integers(parts[11]) + start - center
            y = x + integers(parts[10])
            if arm == "p":
                x, y = -y[::-1], -x[::-1]
            key = (
                int(label[1]),
                b"-" if arm == "p" else b"+",
                1 if label[2] == "PATERNAL" else 2,
            )
            patches[key].append(coverage(x - distance, y - distance))
    return {k: np.array(v) for k, v in patches.items()}


def load(folder, download=False):
    files, ends = fetch(folder, download)
    return [read_set(folder, files, ends, d) for d in (0, 1000, 2000)]


def read_set(folder, files, ends, distance):
    idx = index(folder)
    data = []
    for path in files:
        sample = Path(path).name.split(".")[0]
        a, src = collect(
            folder / SHORT / (sample + ".telo_center.txt.gz"), idx, False, distance
        )
        b, dst = collect(folder / path, idx, True, distance)
        data.append((unique(a + b, src), unique(a + b, dst)))
    c, hg = collect(folder / HG, distance=distance)
    return data, unique(c, hg), [outside(folder, ends, t, distance) for t in (0.5, 0.4)]
