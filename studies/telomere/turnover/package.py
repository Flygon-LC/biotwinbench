"""Create an allowlisted standalone bundle with reproducible timestamps."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import view

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("studies/telomere/turnover")
FILES = [
    "README.md",
    "PLAN.md",
    "HISTORY.md",
    "BIEGLER.md",
    "CEILING.md",
    "ceiling.py",
    "STRESS.md",
    "alter.py",
    "biegler.py",
    "stress.py",
    "group.py",
    "history.py",
    "diagnostics.py",
    "changes.py",
    "sources.py",
    "requirements.txt",
    "template.html",
    "demo.html",
    "view.py",
    "results.json",
    "replay.py",
    "verify.py",
    "package.py",
]


def build(target):
    view.check()
    paths = [
        Path("LICENSE"),
        Path("biotwinbench/simulators/telomere_turnover.py"),
        Path("tests/test_telo_turnover.py"),
        *(BASE / f for f in FILES),
    ]
    files = {str(p): (ROOT / p).read_bytes() for p in paths}
    files["README.md"] = b"""# TeloBench research replay

[Open the interactive comparison](studies/telomere/turnover/demo.html)
or [read the study and reproduce all scores](studies/telomere/turnover/README.md).
Run commands from this directory. Check file integrity with `sha256sum -c SHA256SUMS`.
The bundle includes summaries and code. The published figures and tables stay with their publishers.
Run the source replay with a private local cache as described in the study README.
The code license does not apply to third-party publications.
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
            info = ZipInfo("TeloBench-turnover/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
