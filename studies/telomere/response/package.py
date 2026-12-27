"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/response")
INCLUDE = [
    "ALIGNMENT.md",
    "BLEND.md",
    "COVERAGE.md",
    "DISJOINT.md",
    "PLAN.md",
    "README.md",
    "TIMING.md",
    "TRANSFER.md",
    "alignment.json",
    "alignment.py",
    "audit.R",
    "cohort.py",
    "counts.txt",
    "demo.html",
    "evaluate.py",
    "external.py",
    "extract.R",
    "package.py",
    "public.py",
    "replay.py",
    "requirements.txt",
    "results.json",
    "timing.json",
    "timing.py",
    "transfer.json",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_response.py"),
            Path("tests/test_telo_response.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/response/demo.html) offline.
Read [the study and limitations](studies/telomere/response/README.md) before running.

For the full replay use a fresh Python 3.14 environment and base R 4.5 with Rscript on the path, then run from the extracted folder.

```sh
python -m pip install -r studies/telomere/response/requirements.txt
python -m unittest tests.test_telo_response
python replay.py ~/.cache/telobench-response --download
```

Allow 700 MB for the sources. Remove --download to repeat with verified local inputs. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-response/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
