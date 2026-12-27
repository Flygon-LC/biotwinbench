"""Package only explicitly listed code, aggregate scores, plans and notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/gate")
INCLUDE = [
    "README.md",
    "PLAN.md",
    "DECELERATION.md",
    "sources.py",
    "evaluate.py",
    "deceleration.py",
    "direct.py",
    "results.json",
    "deceleration.json",
    "requirements.txt",
    "view.py",
    "template.html",
    "demo.html",
    "package.py",
    "replay.py",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_gate.py"),
            Path("tests/test_telo_gate.py"),
        ]
    }
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/gate/demo.html) offline.
Read [the study and limitations](studies/telomere/gate/README.md) before running.

Use Python 3.14 and the instructions in the study README to verify the aggregate archives offline and optionally rerun from the pinned public files. Run `sha256sum -c SHA256SUMS` from this folder to check integrity. The code license does not cover the source publications.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "biotwinbench",
        "biotwinbench/simulators",
        "tests",
    ):
        files[package + "/__init__.py"] = b""
    files["SHA256SUMS"] = "".join(
        f"{sha256(content).hexdigest()}  {name}\n"
        for name, content in sorted(files.items())
    ).encode()
    with ZipFile(target, "w") as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo("TeloBench-gate/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
