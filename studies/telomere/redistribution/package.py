"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/redistribution")
INCLUDE = [
    "PLAN.md",
    "CONTRAST.md",
    "WINDOW.md",
    "CALIBRATION.md",
    "CERTIFICATE.md",
    "TRADEOFF.md",
    "README.md",
    "calibration.py",
    "calibration.json",
    "contrast.py",
    "contrast.json",
    "window.py",
    "window.json",
    "tradeoff.py",
    "tradeoff.json",
    "certificate.py",
    "certificate.json",
    "check_curve.py",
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
            Path("biotwinbench/simulators/telomere_redistribution.py"),
            Path("tests/test_telo_redistribution.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["check_curve.py"] = (ROOT / STUDY / "check_curve.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/redistribution/demo.html) offline.
Read [the study and limitations](studies/telomere/redistribution/README.md) before running.

For the calibration bound alone use Python 3.11+ without packages. See the study notes for the input format.

For the full replay use a fresh Python 3.13 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.5 scipy==1.18.1 pillow==13.0.0 pymupdf==2.3
python -m unittest tests.test_telo_redistribution
python replay.py ~/.cache/telobench-redistribution --download
```

Allow 5 MB for the sources. Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-redistribution/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
