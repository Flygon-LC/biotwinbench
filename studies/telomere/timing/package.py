"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/timing")
INCLUDE = [
    "AGE.md",
    "PLAN.md",
    "PENALTY.md",
    "README.md",
    "age.json",
    "age.py",
    "results.json",
    "evaluate.py",
    "checks.json",
    "checks.py",
    "package.py",
    "replay.py",
    "sources.json",
    "sources.py",
    "demo.html",
    "demo.py",
    "layout.html",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_timing.py"),
            Path("tests/test_telo_timing.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/timing/demo.html) offline.
Read [the study and limitations](studies/telomere/timing/README.md) before running.

Use a fresh Python 3.13 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.5 openpyxl==3.1.5 pyBigWig==0.3.30 pymupdf==2.3
python -m unittest tests.test_telo_timing
python replay.py ~/.cache/telobench-timing --download
```

Allow 250 MB for the sources. Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-timing/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
