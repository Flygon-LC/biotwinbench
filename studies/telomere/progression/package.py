"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/progression")
INCLUDE = [
    "ASSAYS.md",
    "BRIDGE.md",
    "FOLLOWUP.md",
    "MATRIX.md",
    "PLAN.md",
    "README.md",
    "assay.json",
    "bridge.json",
    "followup.json",
    "results.json",
    "assay.py",
    "bridge.py",
    "followup.py",
    "sources.py",
    "evaluate.py",
    "expression.py",
    "audit.py",
    "demo.py",
    "layout.html",
    "demo.html",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_progression.py"),
            Path("tests/test_telo_progression.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/progression/demo.html) offline.
Read [the study and limitations](studies/telomere/progression/README.md) before running.

Use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 openpyxl==3.1.5 scipy==1.18.1
python -m unittest tests.test_telo_progression
python replay.py ~/.cache/telobench-timed --download --audit --full
```

Remove --download to repeat with verified local inputs. Keep --full to download the 1.88 GB expression matrix and reproduce every comparison and uncertainty range. The default with --audit checks all three primary clinical point estimates using a second implementation and reruns the assays and the first landmark analysis. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-timed-forecast/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
