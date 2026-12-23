"""Build the two PhysioNet hospital panels for BioTwinBench 3.0.

See spec/v3_vitals.md for provenance, sampling, exclusions and data hashes.
The command prints counts only. Keep the downloaded files outside the checkout.
"""

import argparse
import csv
import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException, HTTPSConnection
from itertools import islice
from pathlib import Path
from statistics import fmean

NAMES = ("HR", "O2Sat", "MAP", "Resp")
SITE_SHA256 = {
    "A": "d2bfcef80e5a7b60e0b6d8cff485513b998f50d159a335caef92c9561ffd9492",
    "B": "2f2e14fc782b9bae139bd129a61f74ea2108d2164603b9fd83bf233aa94e6847",
}


def windows(rows):
    """Return four six-hour means for an eligible record, otherwise None."""
    rows = list(islice(rows, 24))
    if len(rows) != 24:
        return None
    age = float(rows[0]["Age"])
    if not math.isfinite(age) or age < 65:
        return None
    points = []
    for start in range(0, 24, 6):
        point = []
        for name in NAMES:
            values = [float(row[name]) for row in rows[start : start + 6]]
            observed = [v for v in values if not math.isnan(v)]
            if not observed or not all(map(math.isfinite, observed)):
                return None
            mean = fmean(observed)
            if mean <= 0 or not math.isfinite(mean):
                return None
            point.append(mean)
        points.append(tuple(point))
    return tuple(points)


def _paths(folder, site):
    # The first 2,000 filenames in each v1.0.0 directory are contiguous.
    offset = {"A": 0, "B": 100000}[site]
    directory = Path(folder) / f"training_set{site}"
    for number in range(offset + 1, offset + 2001):
        yield directory / f"p{number:06d}.psv"


def _site(folder, site):
    digest = hashlib.sha256()
    records = {}
    for path in _paths(folder, site):
        raw = path.read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        points = windows(csv.DictReader(raw.decode("ascii").splitlines(), delimiter="|"))
        if points is not None:
            records[path.stem] = points
    if digest.hexdigest() != SITE_SHA256[site]:
        raise ValueError(f"PhysioNet hospital {site} source hash mismatch")
    return records


def build(folder):
    """Return the training and held-out panels, keyed only in memory."""
    return _site(folder, "A"), _site(folder, "B")


def _fetch_batch(paths):
    connection = HTTPSConnection("physionet-open.s3.amazonaws.com", timeout=30)
    try:
        for path in paths:
            if path.exists():
                continue
            key = f"/challenge-2019/1.0.0/training/{path.parent.name}/{path.name}"
            for attempt in range(4):
                try:
                    connection.request("GET", key)
                    response = connection.getresponse()
                    raw = response.read()
                    if response.status != 200:
                        raise OSError(f"PhysioNet download returned HTTP {response.status}")
                    break
                except (OSError, HTTPException):
                    connection.close()
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            temporary = path.with_suffix(".part")
            temporary.write_bytes(raw)
            temporary.replace(path)
    finally:
        connection.close()


def download(folder):
    """Fetch just the pinned sample from PhysioNet's public S3 bucket."""
    paths = [p for site in SITE_SHA256 for p in _paths(folder, site)]
    for directory in {p.parent for p in paths}:
        directory.mkdir(parents=True, exist_ok=True)
    workers = 6
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(_fetch_batch, (paths[i::workers] for i in range(workers))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing records")
    args = parser.parse_args()
    if args.download:
        download(args.folder)
    train, test = build(args.folder)
    print(f"Hospital A (train) {len(train)}, hospital B (test) {len(test)}")
