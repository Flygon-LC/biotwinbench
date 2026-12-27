"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/anchor")
INCLUDE = [
    "PLAN.md",
    "PATTERN.md",
    "TAIL.md",
    "PAIRS.md",
    "pattern.py",
    "pattern.json",
    "README.md",
    "check.py",
    "tail.py",
    "tail.json",
    "sources.py",
    "evaluate.py",
    "results.json",
    "pairs.py",
    "pairs.json",
    "package.py",
    "replay.py",
    "demo.html",
    "layout.html",
    "demo.py",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_anchor.py"),
            Path("tests/test_telo_anchor.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    for name in ("hematology",):
        prefix = "studies/telomere/" + name + "/"
        files[prefix + "__init__.py"] = b""
        files[prefix + "sources.py"] = (ROOT / prefix / "sources.py").read_bytes()
    common = "biotwinbench/simulators/telomere_profiles.py"
    files[common] = (ROOT / common).read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/anchor/demo.html) offline.
Read [the study and limitations](studies/telomere/anchor/README.md) before running.

The exact calibration check alone needs only Python. From the standalone folder, run `python studies/telomere/anchor/check.py /path/to/11265777.xml` on the pinned public XML.

For the full replay use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 xlrd==2.0.2 pypdf==7.4.2
python -m unittest tests.test_telo_anchor
python replay.py ~/.cache/telobench-anchor --download
```

Allow 10 MB for the sources. Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-anchor/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
