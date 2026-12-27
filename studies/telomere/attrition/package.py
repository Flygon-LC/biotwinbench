"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/attrition")
INCLUDE = [
    "PLAN.md",
    "ANCHOR.md",
    "REFIT.md",
    "SEPARATION.md",
    "SHRINKAGE.md",
    "README.md",
    "anchor.py",
    "anchor.json",
    "separation.py",
    "separation.json",
    "refit.py",
    "refit.json",
    "shrinkage.py",
    "shrinkage.json",
    "evaluate.py",
    "results.json",
    "package.py",
    "replay.py",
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
            Path("studies/telomere/timing/sources.py"),
            Path("biotwinbench/simulators/telomere_attrition.py"),
            Path("tests/test_telo_attrition.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/attrition/demo.html) offline.
Read [the study and limitations](studies/telomere/attrition/README.md) before running.

Use a fresh Python 3.13 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.5 openpyxl==3.1.5 pillow==13.0.0 pymupdf==2.3
python -m unittest tests.test_telo_attrition
python replay.py ~/.cache/telobench-attrition --download
```

Allow 25 MB for the sources. Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "studies/telomere/timing",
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
            info = ZipInfo("TeloBench-attrition/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
