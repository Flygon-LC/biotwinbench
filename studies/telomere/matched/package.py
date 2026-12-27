"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from studies.telomere.kinetics.package import INCLUDE as PREVIOUS

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/matched")
KINETICS = STUDY.parent / "kinetics"
INCLUDE = [
    "PLAN.md",
    "COUNTS.md",
    "SHIFT.md",
    "COPY.md",
    "SHAPE.md",
    "THIRD.md",
    "README.md",
    "study.py",
    "copies.py",
    "shape.py",
    "compare.py",
    "demo.py",
    "shift.py",
    "third.py",
    "package.py",
    "replay.py",
    "results.json",
    "compare.json",
    "copies.json",
    "third.json",
    "panels.json",
    "shape.json",
    "shift.json",
    "layout.html",
    "demo.html",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            *(KINETICS / name for name in PREVIOUS),
            Path("biotwinbench/simulators/telomere_matched.py"),
            Path("tests/test_telo_matched.py"),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_kinetics.py"),
            Path("tests/test_telo_kinetics.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open either offline comparison.

- [Which copy is longer?](studies/telomere/matched/demo.html) and [study notes](studies/telomere/matched/README.md)
- [What starting length misses](studies/telomere/kinetics/demo.html)
Read [the study and limitations](studies/telomere/kinetics/README.md) before running.

Use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 pypdf==7.4.2
python -m unittest tests.test_telo_kinetics tests.test_telo_matched
python replay.py ~/.cache/telobench-copies --download
python -m studies.telomere.kinetics.replay ~/.cache/telobench-copies --download
```

Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        str(KINETICS),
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
            info = ZipInfo("TeloBench-copies/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
