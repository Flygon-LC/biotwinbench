"""Obtain only three pinned HIPC-II members (v1). Source data stay outside the repository."""

import hashlib
import tempfile
import zlib
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = "https://api.figshare.com/v2/file/download/31615370"
SIZE = 4250394143
FILES = {
    "btm_list_2020_12_23.rds": (
        931738243,
        29824,
        "fb82fcd4ddcfb4d5e5205cc1998d6e509825b853eba726cc3b4c085ea8fc308e",
    ),
    "immdata_all.rds": (
        4133452365,
        271235,
        "2cc09c979d4d8bb4c39d88ce7a8ef9073b5a5caa2e0ccc31aab08af04afd34ae",
    ),
    "all_noNorm_withResponse_eset.rds": (
        383717200,
        548020957,
        "850eb1275d9092c495ad152545f5cfea5d5c77edb1733e48f62e2321a09d8d45",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(dest, start, length):
    limit = start + length
    tag = f"bytes={start}-{limit - 1}"
    req = Request(URL, headers={"Range": tag})
    dec = zlib.decompressobj(-15)
    with urlopen(req, timeout=180) as r, dest.open("wb") as out:
        if (
            r.status != 206
            or r.headers.get("Content-Range") != f"bytes {start}-{limit - 1}/{SIZE}"
        ):
            raise ValueError("Expected a byte range. Use the v1 archive instead.")
        while chunk := r.read(1024 * 1024):
            out.write(dec.decompress(chunk))
        out.write(dec.flush())
        if not dec.eof or dec.unused_data:
            raise ValueError("Truncated or invalid member")


def verify(cache, fetch=False):
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    for name, (start, length, expected) in FILES.items():
        path = cache / name
        if path.is_symlink():
            raise ValueError("Unexpected symlink")
        if not path.exists() and (fetch or (cache / "immunesignatures.zip").is_file()):
            print("Verifying", name, flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                scratch = Path(tmp) / name
                if (cache / "immunesignatures.zip").is_file():
                    from shutil import copyfileobj

                    with (
                        ZipFile(cache / "immunesignatures.zip") as z,
                        z.open("data/" + name) as src,
                        scratch.open("wb") as target,
                    ):
                        copyfileobj(src, target)
                else:
                    download(scratch, start, length)
                if digest(scratch) != expected:
                    raise ValueError(f"Public member changed: {name}")
                scratch.replace(path)
        if digest(path) != expected:
            raise ValueError(f"Unverified file: {path}")
