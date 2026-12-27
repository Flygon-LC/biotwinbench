"""Verify source material locally. Only aggregate estimates leave this study."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
from pypdf import PdfReader

from .stress import STRESS

FILES = {
    "methodology.csv": (
        "https://zenodo.org/records/3929510/files/empirical%20data.csv",
        "1c645d89ee6b4cb4a62b97d3c94656c62bc3f3371723ee8bc1b4a40cf697ba19",
    ),
    "blsa.jpg": (
        "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/28d4/5421624/56e5e73fd944/nihms813806f1.jpg",
        "5ab1b657ceac7d28195c7d23b54ad862f7500e01847149825aecb56f54faad96",
    ),
    "surgery.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9818052.1/PMC9818052.1.pdf",
        "9922111885bc619c2a1d0461e2b105296ef126705c76573178b34632a50a37ac",
    ),
    "alter.pdf": (
        "https://haematologica.org/article/download/6236/32663",
        "292607983be2de74bf2e747989e1415c2e28aa528c9638936346d6f09b1c9ef0",
    ),
    **STRESS,
}


def verify(folder, download=False, files=FILES):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Cache must be outside the checkout")
    if download:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Use a private, mode 0700 cache directory")
    for name, (url, expected) in files.items():
        path = root / name
        if path.is_symlink():
            raise ValueError("Cache entry is a symlink")
        if not path.exists() and download:
            with urlopen(
                Request(
                    url,
                    headers={
                        "User-Agent": "BioTwinBench public research replay (+https://github.com/Flygon-LC/biotwinbench)"
                    },
                ),
                timeout=150,
            ) as response:
                content = response.read(24000000)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Download changed for {name}")
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cache checksum mismatch for {name}")
    return root


def rolles(root):
    """Figure 2. Axis origins taken from tick paths. Each circle is four cubics."""
    ops = PdfReader(root / "surgery.pdf").pages[3].get_contents().operations
    panels = []
    for j, (a, b, n) in enumerate([(683, 811, 35), (1751, 1890, 32)]):
        xmin, y0 = map(float, ops[a][0][4:])
        span = float(ops[a + 2][0][0])
        ymin = float(ops[b][0][-1])
        dy = float(ops[b + 2][0][-1]) / 7
        if abs((y0 - ymin) / dy - 3) > 0.005 or not 126 < span < 130:
            raise ValueError("Unexpected axis calibration")
        dots = []
        for i, (_, op) in enumerate(ops):
            if (
                op == b"f"
                and ops[i - 1][1] == b"c"
                and 860 < i < 2750
                and (i > 2075) == j
            ):
                if [o for _, o in ops[i - 6 : i]] != [
                    b"cm",
                    b"m",
                    b"c",
                    b"c",
                    b"c",
                    b"c",
                ]:
                    raise ValueError("Unexpected marker path")
                origin = np.array(ops[i - 6][0][4:], float)
                # First point and diametrically opposite endpoint.
                p, q = (np.array(ops[k][0][-2:], float) for k in [i - 5, i - 3])
                if np.linalg.norm(p) > 1e-5:
                    raise ValueError("Unexpected circle origin")
                cx, cy = origin + (p + q) / 2
                dots.append([30 + 50 * (cx - xmin) / span, (cy - y0) / dy])
        if len(dots) != n or not all(30 <= x <= 80 and -3 <= y <= 4 for x, y in dots):
            raise ValueError("Unexpected panel extent or size")
        panel = np.array(dots)
        panels.append(panel[np.argsort(panel[:, 0], kind="stable")])
    return tuple(panels)
