"""Verify published charts and extract the control variables and BJ readout."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
CDN = "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/"
FILES = {
    "coloc.jpg": (
        CDN + "cd71/491830/c9ae73aeced2/zmk0080427810002.jpg",
        "72e8df80272eaeb96556b3836b0816939a6f67d119d86fd9bdb61b0da621f35f",
    ),
    "wise.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC2695537.1/PMC2695537.1.xml",
        "2e75f3009a91e2a1bbdc65a6bc260cd72d61b24122a2dbbfb95f55127e0b0fee",
    ),
    "f2.jpg": (
        CDN + "869e/1888678/bf357eac0e46/7601719f2.jpg",
        "2fa4204432aaa6d75e70c44a579face4a053035cb337e69f25f4b29e06172f3b",
    ),
    "f3.jpg": (
        CDN + "869e/1888678/1d47ac205ec3/7601719f3.jpg",
        "758aa08cb4e3dd693112939c1ca5067752914f662cd0a9f12fcb38f2a9b1a9d6",
    ),
    "bj.jpg": (
        CDN + "cd71/491830/56c1469970f6/zmk0080427810001.jpg",
        "2b5a86c8e663cacf8cc2a1608cb07c8b65585d2e21bc46ac99e4e424d73bff76",
    ),
}
PINS = {
    "PLAN.md": "6845cc600ca7fc04fe56f0c31c208bbebbcf8d7297a6f94a1756fe2ab4473417",
    "heights.json": "9b1aec372daf32239c3e6c850b7f498826a0766a6e79939dd8ebb079ada85d79",
}
CHROMS = [n for n in range(1, 23) if n not in {13, 14, 15, 21, 22}]
ARMS = [str(n) + a for n in CHROMS for a in "pq"]
# Earlier study, Fig 1E and 4B. Manual order, equal signs denote displayed ties.
FIRST = "17q 19q 3q 7p 12p 1p 9p 16p=11p 18q 19p 20q=5p 1q 10p 17p 16q 2q 8q 9q 6p 18p 12q 8p 20p 4p=5q 10q 3p 6q 7q 11q 2p=4q"
SECOND = "17q 19q 20q=16q 9p=5p 18q 17p 16p 20p 1p 8q 1q 2q=10p 12p=11p=19p 7p 18p 4p 3q 12q 6p 5q 9q 8p 10q 7q=4q 6q 11q 2p 3p"


def order(text):
    pairs = [(k, i) for i, group in enumerate(text.split()) for k in group.split("=")]
    if len(pairs) != 34 or set(dict(pairs)) != set(ARMS):
        raise ValueError("Check the transcription")
    return np.array([dict(pairs)[k] for k in ARMS])


def figures(root, download):
    if download:
        root.mkdir(exist_ok=True, parents=True)
    for key, (url, h) in FILES.items():
        path = root / key
        if not path.exists() and download:
            with urlopen(url, timeout=60) as f:
                content = f.read(2000000)
            if sha256(content).hexdigest() != h:
                raise ValueError(key)
            with path.open("xb") as f:
                f.write(content)
        if sha256(path.read_bytes()).hexdigest() != h:
            raise ValueError(key)


def relative(v):
    return (v[:, None] > v).mean(1) + 0.5 * (v[:, None] == v).mean(1)


def bj(img, threshold):
    vals = []
    for a in ARMS:
        j = 2 * (int(a[:-1]) - 1) + int(a[-1] == "q")
        x = round(41 + 584 * (j + 0.5) / 48)
        bar = np.median(img[430:723, x - 4 : x + 5], 1)
        top = 431 + np.flatnonzero(bar > threshold)[-1]
        vals.append((723 - top) / 6.6)
    return vals


def load(root, download=False):
    for f, h in PINS.items():
        if sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise ValueError(f)
    figures(root, download)
    d = json.loads((HERE / "heights.json").read_text())
    if d["chromosomes"] != CHROMS:
        raise ValueError("incorrect chromosome order")
    table = ElementTree.parse(root / "wise.xml").findall(".//table-wrap")[1]
    wise = {
        r[0].text: [float(c.text) for c in r[1:]] for r in table.findall(".//tr")[1:]
    }
    arm, external = np.array([wise[a] for a in ARMS]).T
    timing = (relative(order(FIRST)) + relative(order(SECOND))) / 2
    with Image.open(root / "bj.jpg") as im:
        img = np.array(im.convert("L"))
    result = {
        "arms": ARMS,
        "controls": np.column_stack(
            [
                np.arange(len(arm)) % 2,
                arm,
                arm + arm[np.arange(len(arm)) ^ 1],
                external,
                timing,
            ]
        ).tolist(),
        "length": [d[n + "_length"] for n in ("BJ", "MRC5")],
        "signal": [d[n + "_signal"] for n in ("BJ", "MRC5")],
        "zou": [bj(img, t) for t in [172, 155, 195]],
    }
    if not all(
        np.isfinite(result[k]).all() for k in ("length", "signal", "controls", "zou")
    ):
        raise ValueError("missing readings")
    return result
