"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/damage")
INCLUDE = [
    "PLAN.md",
    "ROBUST.md",
    "AUDIT.md",
    "README.md",
    "demo.html",
    "template.html",
    "profiles.json",
    "heights.json",
    "results.json",
    "robust.json",
    "audit.json",
    "sources.py",
    "evaluate.py",
    "robust.py",
    "audit.py",
    "view.py",
    "package.py",
    "requirements.txt",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_damage.py"),
            Path("tests/test_telo_damage.py"),
        ]
    }
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/damage/demo.html) offline.
Read [the study and limitations](studies/telomere/damage/README.md) before running.


Use Python 3.14 and the instructions in the study README to replay these tests from the included profiles. Run `sha256sum -c SHA256SUMS` from this folder to verify the files. The optional online replay verifies five public files. The code license does not cover the source publications.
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
            info = ZipInfo("TeloBench-damage/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
