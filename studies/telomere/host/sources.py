"""Recover published methylation features locally. Never write sample-level reports."""

import json
from hashlib import sha256
from urllib.request import urlopen

LU = "6079db3cadca4af5f2c5007e7a11a777f40759398ccf5dd8f94d98981ef2ea10"
WEIGHTS = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC6738410.1/aging-11-102173-s003.xlsx"
)
BASE = "https://data.mendeley.com/public-api/datasets/j5krtjfj6y/files/"
FILES = [
    (
        "batch1.csv",
        "a18042bd-7879-425e-b44b-a74e1fa0bdf1",
        "0aa59e4148a3918871b7eb183468668cb8323f020f4609988f151a6dcd75363d",
    ),
    (
        "batch2.csv",
        "c3a0b6f5-1db1-4d04-9e63-e622a32a7f16",
        "0810b6ce6414a456b0c2921020c16825d3fa2ebda3b457a92de0f18648681a0f",
    ),
    (
        "comRand.csv",
        "978ce58f-c37f-4747-9ec8-8261c2af8dc7",
        "8def7df9e5ba102f68e54d25d95b147794202e9469d41e5dbca02f11ebce897c",
    ),
]
SELECTED = {
    "batch1.csv": "7b72857780b3e26a6528b0ad6da313b04b913702e63aef1ae899ce149307ffb4",
    "batch2.csv": "67977f8b39125ef53f93b01959933bde331b8062ce82065b78337e9de4108ee0",
}


def verified(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")


def model(path):
    import openpyxl

    verified(path, LU)
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book.active.values)[6:]
        w = dict(r[:2] for r in rows[1:])
        if len(w) != 140 or rows[0][0] != "Intercept":
            raise ValueError("Coefficient format")
        return rows[0][1], w
    finally:
        book.close()


def select(stream, probes, digest):
    """Stream arbitrary binary chunks. Keep exact lines for only the score's probes."""
    h = sha256()
    keep = {probe.encode("ascii") for probe in probes}
    rows = []
    rest = b""
    for block in stream:
        h.update(block)
        parts = (rest + block).split(b"\n")
        rest = parts.pop()
        if parts and not rows:
            rows.append(parts.pop(0))
        rows.extend(
            line for line in parts if line.partition(b",")[0].strip(b'"') in keep
        )
    if rest and rest.partition(b",")[0].strip(b'"') in keep:
        rows.append(rest)
    if h.hexdigest() != digest:
        raise ValueError("Unexpected source digest")
    return b"\n".join(rows) + b"\n"


def put(path, data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError("Download mismatch")
    with path.open("xb") as stream:
        stream.write(data)


def download(folder):
    """Allow only a checked, compact private cache. No complete array retained."""
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / "lu3.xlsx"
    if not path.exists():
        with urlopen(WEIGHTS, timeout=90) as stream:
            put(path, stream.read(), LU)
    _, w = model(path)
    for name, uid, digest in FILES:
        raw = name == "comRand.csv"
        path = folder / (name if raw else name + ".sel")
        expected = digest if raw else SELECTED[name]
        if path.exists():
            verified(path, expected)
            continue
        print(f"Reading {name}", flush=True)
        with urlopen(BASE + uid + "/file_downloaded", timeout=60) as resp:
            url = json.load(resp)["url"]
        if not url.startswith("https://"):
            raise ValueError("Unexpected source URL")
        with urlopen(url, timeout=120) as resp:
            data = (
                resp.read()
                if raw
                else select(iter(lambda: resp.read(1024 * 1024), b""), w, digest)
            )
        put(path, data, expected)
