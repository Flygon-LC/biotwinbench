"""Create an allowlisted standalone bundle with reproducible timestamps."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import view

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("studies/telomere/readout")
FILES = [
    "README.md",
    "PLAN.md",
    "AUDIT.md",
    "MIXTURE.md",
    "mixture.py",
    "assay.py",
    "cells.py",
    "families.py",
    "package.py",
    "replay.py",
    "sources.py",
    "view.py",
    "results.json",
    "demo.html",
    "template.html",
    "requirements.txt",
]


def build(target):
    view.check()
    paths = [
        Path("LICENSE"),
        Path("biotwinbench/simulators/telomere_readout.py"),
        Path("tests/test_telo_readout.py"),
        *(BASE / f for f in FILES),
        Path("tests/test_telo_readout_cells.py"),
    ]
    files = {str(p): (ROOT / p).read_bytes() for p in paths}
    files["README.md"] = b"""# TeloBench research replay

[Open the interactive comparison](studies/telomere/readout/demo.html)
or [read the study and reproduce all scores](studies/telomere/readout/README.md).
Run commands from this directory. Check file integrity with `sha256sum -c SHA256SUMS`.
The bundle includes summaries and code. You can download the public sources directly from their publishers.
Run the source replay with a private local cache as described in the study README.
The code license does not apply to third-party publications or data.
"""
    for folder in (
        "studies",
        "studies/telomere",
        str(BASE),
        "tests",
        "biotwinbench",
        "biotwinbench/simulators",
    ):
        files[folder + "/__init__.py"] = b""
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    with ZipFile(target, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo("TeloBench-readout/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
