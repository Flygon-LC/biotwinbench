"""Read small public, position-indexed GWAS Catalog summary slices over HTTPS."""

import gzip
import hashlib
import http.client
import io
import struct
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST = "ftp.ebi.ac.uk"
TRAITS = {
    "susceptibility": 90984755,
    "fvc": 90258669,
    "dlco": 90258670,
    "survival": 90295971,
}


def path(id):
    k = id // 1000 * 1000
    return f"/pub/databases/gwas/summary_statistics/GCST{k + 1}-GCST{k + 1000}/GCST{id}/harmonised/GCST{id}.h.tsv.gz"


def index(content):
    f = io.BytesIO(gzip.decompress(content))
    if f.read(4) != b"TBI\1":
        raise ValueError("Invalid index")
    n, _, c, p, _, _, _, s = struct.unpack("<8i", f.read(32))
    names = f.read(s).decode().rstrip("\0").split("\0")
    if len(names) != n or (c, p) != (1, 2):
        raise ValueError("Expected standard GWAS positions")

    def integer():
        return struct.unpack("<i", f.read(4))[0]

    out = {}
    for name in names:
        for _ in range(integer()):
            f.read(4)
            f.seek(16 * integer(), 1)
        count = integer()
        out[name] = struct.unpack(f"<{count}Q", f.read(count * 8))
    return out


def intervals(table, positions):
    # The linear index gives a lower bound on the first BGZF block of each 16kb bin.
    # Include the next window's first block, and check coordinate coverage separately.
    spans = [(0, 65535)]
    for chrom, pos in positions:
        refs = table[str(chrom)]
        idx = (pos - 1) >> 14
        if idx >= len(refs):
            continue
        start = refs[idx] >> 16
        end = refs[min(idx + 1, len(refs) - 1)] >> 16
        if end < start:
            raise ValueError("Position outside the indexed range")
        spans.append((start, end + 65535))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 45000:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def decode(raw):
    lines = []
    while len(raw) >= 18:
        if raw[:3] != b"\x1f\x8b\x08" or raw[12:14] != b"BC":
            raise ValueError("Invalid BGZF")
        n = int.from_bytes(raw[16:18], "little") + 1
        if n > len(raw):
            break
        lines.append(zlib.decompress(raw[:n], 31))
        raw = raw[n:]
    return b"".join(lines).split(b"\n")[:-1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Fetch:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.conn = None

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None

    def get(self, id, span=None):
        suffix = ".tbi" if span is None else f"-{span[0]}-{span[1]}.bgz"
        file = self.folder / (str(id) + suffix)
        if file.is_file():
            return file.read_bytes()
        for i in range(7):
            try:
                if not self.conn:
                    self.conn = http.client.HTTPSConnection(HOST, timeout=25)
                headers = {} if not span else {"Range": f"bytes={span[0]}-{span[1]}"}
                self.conn.request(
                    "GET", path(id) + (".tbi" if not span else ""), headers=headers
                )
                r = self.conn.getresponse()
                if r.status != (206 if span else 200):
                    raise OSError(f"Unexpected HTTP {r.status}")
                if span:
                    header = r.getheader("Content-Range", "")
                    total = int(header.rsplit("/", 1)[1])
                    end = min(span[1], total - 1)
                    if header != f"bytes {span[0]}-{end}/{total}":
                        raise ValueError(f"Unexpected range {header}")
                data = r.read()
                if span and len(data) != end - span[0] + 1:
                    raise OSError("Incomplete slice")
                tmp = file.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(file)
                return data
            except (OSError, http.client.HTTPException):
                self.close()
                if i == 6:
                    raise
                time.sleep(min(10, 1 + i * 2))
