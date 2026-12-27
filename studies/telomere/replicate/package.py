"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/replicate")
INCLUDE = ["PLAN.md", "DISAGREEMENT.md", "LAST.md", "RATIO.md", "THIRD.md", "TISSUE.md", "README.md", "audit.py", "demo.py", "disagreement.py", "evaluate.py", "last.py", "ratio.py", "replay.py", "sources.py", "third.py", "tissue.py", "package.py", "results.json", "disagreement.json", "last.json", "ratio.json", "third.json", "tissue.json", "demo.html", "layout.html"]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_terra.py"),
            Path("biotwinbench/simulators/telomere_replicate.py"),
            Path("biotwinbench/simulators/tissue_telomeres.py"),
            Path("studies/telomere/terra/sources.py"),
            Path("studies/telomere/tissues/sources.py"),
            Path("tests/test_telo_replicate.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/replicate/demo.html) offline.
Read [the study and limitations](studies/telomere/replicate/README.md) before running.

Use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 scikit-learn==1.10.0
python -m unittest tests.test_telo_replicate
python replay.py ~/.cache/telobench-replicate --download
```

Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
"""
    for package in (
        "studies",
        "studies/telomere",
        "studies/telomere/terra",
        "studies/telomere/tissues",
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
            info = ZipInfo("TeloBench-replicate/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
