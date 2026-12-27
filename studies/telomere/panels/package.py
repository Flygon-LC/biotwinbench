"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/panels")
INCLUDE = [
    "PLAN.md",
    "COLON.md",
    "tissue.py",
    "tissue.json",
    "TISSUE.md",
    "audit_colon.py",
    "colon.py",
    "colon.json",
    "stress.py",
    "STRESS.md",
    "stress.json",
    "view.py",
    "template.html",
    "SEQUENCE.md",
    "sequence.py",
    "sequence.json",
    "MASK.md",
    "ARM.md",
    "arm.py",
    "audit_arm.py",
    "arm.json",
    "MAPPING.md",
    "PAIR.md",
    "README.md",
    "demo.html",
    "results.json",
    "mask.json",
    "pair.json",
    "requirements.txt",
    "package.py",
    "sources.py",
    "verify.py",
    "evaluate.py",
    "mask.py",
    "pair.py",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("biotwinbench/simulators/telomere_panels.py"),
            Path("tests/test_telo_panels.py"),
        ]
    }
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/panels/demo.html) offline.
Read [the study and limitations](studies/telomere/panels/README.md) before running.

For the full replay use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install -r studies/telomere/panels/requirements.txt
python -m unittest tests.test_telo_panels
export OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
cache=$(mktemp -d)
python -m studies.telomere.panels.evaluate "$cache" --download
python -m studies.telomere.panels.mask "$cache"
python -m studies.telomere.panels.pair "$cache" --download
python -m studies.telomere.panels.verify "$cache"
python -m studies.telomere.panels.arm "$cache" --download
python -m studies.telomere.panels.sequence "$cache" --download
python -m studies.telomere.panels.audit_arm "$cache"
python -m studies.telomere.panels.stress "$cache"
python -m studies.telomere.panels.colon "$cache" --download
python -m studies.telomere.panels.tissue "$cache" --download
python -m studies.telomere.panels.audit_colon "$cache"
```

The initial replay downloads processed public data from NCBI and annotation from UCSC. Reuse the same cache without --download to run offline. No individual study records are bundled. The license covers code. Study source terms apply separately.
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
            info = ZipInfo("TeloBench-panels/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
