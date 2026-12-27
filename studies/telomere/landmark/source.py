"""Aggregate figure audit of Clé et al. Figure 2A. No linkage keys."""

from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, distance_transform_edt, label, maximum_filter

HOST = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10153533.1/"
FILE = "PMC10153533.1.pdf"
DIGEST = "6ff04d3e943c6d6a1f23f215536cfdf22209e8475d4b349e948de6195ad557c4"
PIXELS = 74.4


def read(cache, download=False):
    path = cache / FILE
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(HOST + FILE, timeout=90) as r:
            raw = r.read()
    else:
        raise FileNotFoundError(path)
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("PDF digest mismatch")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    # Embedded page 8 DCT stream, identified with a PDF reader. Fixed only for this digest.
    pic = Image.open(BytesIO(raw[355683 : 355683 + 384888]))
    if pic.size != (2476, 2802):
        raise ValueError("figure size")
    img = np.asarray(pic.convert("L"))
    for y in [56, 205, 354, 503, 651, 801]:
        if img[y, 184] > 100:
            raise ValueError("axis tick mismatch")
    dt = distance_transform_edt(img[:650, 260:990] < 130)
    m, n = label((dt == maximum_filter(dt, 13)) & (dt > 7))
    pts = center_of_mass(dt, m, np.arange(n) + 1)
    # One spurious local maximum at the top edge of the year-one box.
    # The actual second dot spans through row 325 and centers at 316.
    pts = [
        (y, x + 260)
        for y, x in pts
        if not (abs(y - 311) < 1 and abs(x + 260 - 629) < 1)
    ]
    groups = [
        np.array(sorted(y for y, x in pts if abs(x - u) < 125)) for u in (369, 630, 890)
    ]
    if list(map(len, groups)) != [16, 13, 10] or len(pts) != 39:
        raise ValueError("dot counts")
    return [(800.5 - p) / PIXELS for p in groups]


def replicates(cache, download):
    import re

    from pypdf import PdfReader

    path = cache / "pone.0113747.s002.pdf"
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC4237503.1/" + path.name,
            timeout=60,
        ) as r:
            raw = r.read()
    else:
        raise FileNotFoundError(path)
    if (
        sha256(raw).hexdigest()
        != "0452a9bbd6fcf45569db861364f238ffe58e97915f7853acfbf412c748706a4f"
    ):
        raise ValueError("replicate supplement hash")
    if not path.exists():
        path.write_bytes(raw)
    rows = PdfReader(BytesIO(raw)).pages[4].extract_text().splitlines()
    pairs = []
    for row in rows:
        if re.match(r"^F\d+!", row.strip()):
            name, _, _, a, b = row.replace("!", " ").replace(",", ".").split()
            if name != "F" + str(len(pairs) + 1):
                raise ValueError("replicate order")
            pairs.append(abs(float(a) - float(b)))
    if len(pairs) != 23:
        raise ValueError("replicate count")
    return np.array(pairs)
