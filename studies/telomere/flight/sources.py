"""Read only static publication tables. No downloaded code is executed."""

import json
import os
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from studies.telomere.checkpoint.sources import FILES, digest, lymphoma, verify

URL = "https://raw.githubusercontent.com/Jared-Luxton/NASA-astronauts-telomeres-chromosomes/00c16028aad856f3f6942f53d564a04e487082ba/NASA_telomeres/03a%20NASA%20Astros%20Telo%20Data%20Visualization%20and%20Stats.ipynb"
HASH = "80f40037cc81010eea785a667b24da5a6e6e5edee4ded2e256d784b5cdb7d246"
TIMES = ("L-270", "L-180", "L-60", "R+7", "R+60", "R+180", "R+270")


def table(cell):
    html = "".join(cell["outputs"][0]["data"]["text/html"])
    header, _, body = html.partition("</thead>")
    if re.findall("<th>(.*?)</th>", header)[:9] != [
        "timepoint",
        *TIMES,
        "astro number",
    ]:
        raise ValueError("Unexpected table")
    data = {}
    for row in body.split("</tr>")[:-1]:
        (key,) = re.findall("<th>([0-9]+)</th>", row)
        values = re.findall("<td>(.*?)</td>", row)
        if int(key) in data or len(values) != 7:
            raise ValueError("Invalid key or columns")
        data[int(key)] = [float(t) for t in values]
    if sorted(data) != list(range(1, 12)):
        raise ValueError("Missing person")
    return np.array([data[k] for k in sorted(data)])


def read(folder, download=False):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Use a private folder outside the project")
    if download:
        root.mkdir(exist_ok=True, parents=True, mode=0o700)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Private cache required")
    path = root / "display"
    pdf = "2363336.pdf"
    if path.is_symlink() or (root / pdf).is_symlink():
        raise ValueError("Symlinks not supported")
    if download and not path.exists():
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            temp = Path(out.name)
        try:
            with urlopen(URL, timeout=120) as stream, temp.open("wb") as dest:
                dest.write(stream.read(16000000))
            if digest(temp) != HASH:
                raise ValueError("Unexpected notebook")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    if digest(path) != HASH:
        raise ValueError("Unexpected notebook")
    verify(root, download, {pdf: FILES[pdf]})
    c = json.loads(path.read_bytes())["cells"]
    for i, label in [
        (21, "telofish_cluster_rdy_df"),
        (174, "telomerase_cluster_rdy_df"),
    ]:
        if "".join(c[i]["source"]).strip() != label:
            raise ValueError("Assay label mismatch")
    return table(c[21]), table(c[174]), lymphoma(root / pdf)[:, [0, 1, 3]]
