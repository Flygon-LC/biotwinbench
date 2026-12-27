"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/bridge")
INCLUDE = [
    "README.md",
    "PLAN.md",
    "SCALE.md",
    "ALIGN.md",
    "WEIGHT.md",
    "REPEAT.md",
    "POOL.md",
    "CROSS.md",
    "cross.py",
    "cross.json",
    "pool.py",
    "pool.json",
    "inputs.py",
    "evaluate.py",
    "scale.py",
    "align.py",
    "weight.py",
    "repeat.py",
    "results.json",
    "scale.json",
    "align.json",
    "weight.json",
    "repeat.json",
    "requirements.txt",
    "demo.html",
    "template.html",
    "view.py",
    "replay.py",
    "package.py",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("studies/telomere/somatic/sources.py"),
            Path("biotwinbench/simulators/telomere_somatic.py"),
            Path("biotwinbench/simulators/telomere_bridge.py"),
            Path("tests/test_telo_bridge.py"),
        ]
    }
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/bridge/demo.html) offline.
Read [the study and limitations](studies/telomere/bridge/README.md) before running.


Use Python 3.14 and the instructions in the study README to check the aggregate results and rerun the analyses locally. Run `sha256sum -c SHA256SUMS` from this folder to verify the files. The optional full replay checks the underlying public research files. The code license does not cover the source publications.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "studies/telomere/somatic",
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
            info = ZipInfo("TeloBench-bridge/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
