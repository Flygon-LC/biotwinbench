"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/clinical")
INCLUDE = [
    "cutoff.py",
    "cutoff.json",
    "ROUTES.md",
    "OVERLAP.md",
    "routes.json",
    "overlap.json",
    "routes.py",
    "overlap.py",
    "README.md",
    "PLAN.md",
    "RNA.md",
    "LANDMARK.md",
    "ANCHOR.md",
    "RELAPSE.md",
    "evaluate.py",
    "rna.py",
    "relapse.py",
    "anchor.py",
    "landmark.py",
    "audit.py",
    "sources.py",
    "demo.py",
    "results.json",
    "rna.json",
    "relapse.json",
    "anchor.json",
    "landmark.json",
    "demo.html",
    "layout.html",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_clinical.py"),
            Path("tests/test_telo_clinical.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/clinical/demo.html) offline.
Read [the study and limitations](studies/telomere/clinical/README.md) before running.

Use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 openpyxl==3.1.5 scipy==1.18.1
python -m unittest tests.test_telo_clinical
python replay.py ~/.cache/telobench-tumors --download --audit
```

Remove --download to repeat with verified local inputs. Use --quick for only the original study and demo check. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-tumor-forecast/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
