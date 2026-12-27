"""Read only short terminal blocks of the public v1.1 HG002 assembly for coordinate registration."""

import gzip
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.request import Request, urlopen

import numpy as np

BASE = "https://human-pangenomics.s3.us-west-2.amazonaws.com/T2T/HG002/assemblies/hg002v1.1.fasta.gz"


def segments(folder, download):
    pairs = np.fromfile(folder / "v11.gzi", dtype="<u8")
    offsets = np.vstack(([0, 0], pairs[1:].astype(np.int64).reshape(-1, 2)))

    def ranges():
        for row in (folder / "v11.fai").read_text().splitlines():
            chrom, length, start, bases, line = row.split()
            if not re.fullmatch(r"chr[0-9]+_(MATERNAL|PATERNAL)", chrom):
                continue
            n, start, bases, line = map(int, (length, start, bases, line))
            for arm, first in (("p", 0), ("q", n - 40000)):
                pos = start + first // bases * line + first % bases
                i, j = np.searchsorted(offsets[:, 1], [pos, pos + 40700], side="right")
                lo, begin = offsets[i - 1]
                hi = offsets[j, 0]
                yield chrom, arm, n, lo, hi, pos - begin

    def read(item):
        chrom, arm, n, lo, hi, delta = item
        p = folder / f"end-{lo}-{hi}.gz"
        if download and not p.exists():
            req = Request(BASE, headers={"Range": f"bytes={lo}-{hi - 1}"})
            with urlopen(req, timeout=90) as f:
                if f.status != 206:
                    raise ValueError("Range requests required")
                raw = f.read(hi - lo + 1)
            if len(raw) != hi - lo:
                raise ValueError("Incomplete block")
            p.write_bytes(raw)
        seq = (
            gzip.decompress(p.read_bytes())[delta:].replace(b"\n", b"")[:40000].upper()
        )
        if len(seq) != 40000:
            raise ValueError("Short terminal slice")
        if arm == "p":
            seq = seq.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
        return (chrom, arm), (n, seq, sha256(seq).hexdigest())

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(read, ranges()))


def anchors(ends, penalty=0.5):
    out = {}
    for key, (length, seq, _) in ends.items():
        score = np.full(len(seq), -penalty)
        for match in re.finditer(b"(?:TTAGGG)+", seq):
            score[match.start() : match.end()] += 1
        boundary = int(np.cumsum(score[::-1]).argmax()) + 1
        if 1000 <= boundary < 39000:
            out[key] = boundary if key[1] == "p" else length - boundary
    return out
