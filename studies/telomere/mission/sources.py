"""Read one checksum-pinned CSV via a bounded range from the CC BY 4.0 archive."""

import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
from zlib import decompressobj

import numpy as np

URL = "https://zenodo.org/records/21859878/files/AMADEE_dataset_v2_revision.zip"
START = 535996443
END = START + 449 - 1
DIGEST = "d12cacd656d2ad0112ffd36ea93b5a62b23c31be0de995ec4fb76efa452031b2"
VISITS = ("BM", "M03", "M08", "M11", "M15")


def extract():
    with urlopen(
        Request(URL, headers={"Range": f"bytes={START}-{END}"}), timeout=45
    ) as f:
        if (
            f.status != 206
            or f.headers.get("Content-Range") != f"bytes {START}-{END}/609742073"
        ):
            raise ValueError("Expected a partial archive response")
        chunk = f.read(450)
    d = decompressobj(-15)
    data = d.decompress(chunk, 1015)
    if (
        len(chunk) != 449
        or not d.eof
        or d.unused_data
        or sha256(data).hexdigest() != DIGEST
    ):
        raise ValueError("Archive changed")
    return data


def load(folder, download=False):
    path = Path(folder) / "mission-cfRTL.csv"
    if download and not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = extract()
        with path.open("xb") as f:
            f.write(data)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Measurement file changed")
    x = np.full((6, 5, 2), np.nan)
    ref = np.full_like(x, np.nan)
    people = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i = people.setdefault(row["AA"], len(people))
            j = VISITS.index(row["Mission_Day"])
            if (i, j) in seen or i >= 6:
                raise ValueError("Invalid panel")
            seen.add((i, j))
            for k, name in enumerate(["g", "cf"]):
                a, b = (row[name + q + "_Cq"] for q in ("HGF", "TEL"))
                if a in ("", "NA") and b in ("", "NA"):
                    continue
                ref[i, j, k] = float(a)
                x[i, j, k] = float(a) - float(b)
    if len(seen) != 24 or len(people) != 6 or np.isfinite(x).sum() != 47:
        raise ValueError("Unexpected coverage")
    return x, ref
