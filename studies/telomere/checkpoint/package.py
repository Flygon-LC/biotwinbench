"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/checkpoint")
INCLUDE = [
    "PLAN.md",
    "PROLIFERATION.md",
    "AUDIT.md",
    "OUTSIDE.md",
    "outside.py",
    "README.md",
    "demo.html",
    "template.html",
    "results.json",
    "proliferation.json",
    "audit.json",
    "sources.py",
    "evaluate.py",
    "proliferation.py",
    "audit.py",
    "view.py",
    "package.py",
    "requirements.txt",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("studies/telomere/interval/sources.py"),
            Path("biotwinbench/simulators/telomere_proliferation.py"),
            Path("biotwinbench/simulators/telomere_checkpoint.py"),
            Path("tests/test_telo_checkpoint.py"),
        ]
    }
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/checkpoint/demo.html) offline.
Read [the study and limitations](studies/telomere/checkpoint/README.md) before running.


For the full replay use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install -r studies/telomere/checkpoint/requirements.txt
python -m unittest tests.test_telo_checkpoint
export OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
cache=$(mktemp -d)
python -m studies.telomere.checkpoint.evaluate "$cache" --download
python -m studies.telomere.checkpoint.proliferation "$cache" --download
python -m studies.telomere.checkpoint.audit "$cache"
python -m studies.telomere.checkpoint.view
sha256sum -c SHA256SUMS
```

The initial replay downloads two public paper tables and processed GEO data. Use the same private cache without --download for an offline replay. No individual study records are bundled. The license covers code. Study source terms apply separately.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "studies/telomere/interval",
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
            info = ZipInfo("TeloBench-checkpoint/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
