"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/polarity")
INCLUDE = [
    "orientation.py",
    "TAIWAN.md",
    "taiwan.py",
    "taiwan.json",
    "external.json",
    "diagnostic.py",
    "diagnostic.json",
    "calibration.json",
    "PLAN.md",
    "README.md",
    "audit.json",
    "audit.py",
    "cancer.json",
    "demo.html",
    "demo.py",
    "layout.html",
    "matched.json",
    "package.py",
    "replay.py",
    "results.json",
    "sources.py",
]
PREVIOUS = [
    "blocks.py",
    "direction.py",
    "holdout.py",
    "selection.py",
    "sources.py",
    "susceptibility.json",
    "fresh.json",
    "fresh_clinical.json",
    "screen.json",
    "screen_clinical.json",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("studies/telomere/genetics/summary.json"),
            *(Path("studies/telomere/fibrosis") / name for name in PREVIOUS),
            Path("biotwinbench/simulators/telomere_polarity.py"),
            Path("tests/test_telo_polarity.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/polarity/demo.html) offline.
Read [the study and limitations](studies/telomere/polarity/README.md) before running.

Use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 openpyxl==3.1.5
python -m unittest tests.test_telo_polarity
python replay.py
```

The default replay is offline. The optional cancer source verification downloads about 1.04 GB. The blood and fibrosis inputs are pinned extracts from the preceding study. Run `python replay.py --sources ~/.cache/telobench-polarity --download` and repeat without --download to reuse a verified cache. See the study README for data attribution. No individual records are bundled. The license covers code. Study source terms apply separately.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "studies/telomere/genetics",
        "studies/telomere/fibrosis",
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
            info = ZipInfo("TeloBench-polarity/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
