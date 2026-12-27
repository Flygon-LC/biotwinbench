"""Package only explicitly listed code, aggregate scores, plans and notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/mitotic")
INCLUDE = [
    "README.md",
    "requirements.txt",
    "template.html",
    "demo.html",
    "PLAN.md",
    "BOUND.md",
    "SHAPE.md",
    "MATCH.md",
    "LIMIT.md",
    "RELAY.md",
    "PASSAGE.md",
    "CLOCKS.md",
    "results.json",
    "bound.json",
    "shape.json",
    "match.json",
    "limit.json",
    "relay.json",
    "passage.json",
    "clocks.json",
    "bound.py",
    "clocks.py",
    "direct.py",
    "evaluate.py",
    "figure.py",
    "limit.py",
    "match.py",
    "package.py",
    "passage.py",
    "relay.py",
    "replay.py",
    "shape.py",
    "sources.py",
    "view.py",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("studies/telomere/hayflick/sources.py"),
            Path("biotwinbench/simulators/telomere_hayflick.py"),
            Path("biotwinbench/simulators/telomere_mitotic.py"),
            Path("tests/test_telo_mitotic.py"),
        ]
    }
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/mitotic/demo.html) offline.
Read [the study and limitations](studies/telomere/mitotic/README.md) before running.

Use Python 3.14 and the instructions in the study README to verify the aggregate archives offline and optionally rerun from the pinned public files. Run `sha256sum -c SHA256SUMS` from this folder to check integrity. The code license does not cover the source publications.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "studies/telomere/hayflick",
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
            info = ZipInfo("TeloBench-mitotic/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
