"""Write only explicitly listed code, aggregate scores, plans and research notes."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path("studies/telomere/fibrosis")
INCLUDE = [
    "AUDIT.md",
    "DIRECTION.md",
    "HOLDOUT.md",
    "PLAN.md",
    "README.md",
    "REPLICATION.md",
    "audit.json",
    "audit.py",
    "blocks.py",
    "demo.html",
    "demo.py",
    "direction.json",
    "direction.py",
    "dlco.json",
    "dlco_results.json",
    "ehr.json",
    "evaluate.py",
    "fresh.json",
    "fresh_clinical.json",
    "fresh_ehr.json",
    "fvc.json",
    "fvc_results.json",
    "holdout.json",
    "holdout.py",
    "layout.html",
    "package.py",
    "replay.py",
    "replication.json",
    "replication.py",
    "screen.json",
    "screen_clinical.json",
    "screen_ehr.json",
    "selection.py",
    "sources.py",
    "survival.json",
    "survival_results.json",
    "susceptibility.json",
    "susceptibility_results.json",
    "tabix_check.py",
    "usa.json",
    "usa_clinical.json",
    "usa_ehr.json",
    "usa_results.json",
]


def build(target):
    files = {
        str(p): (ROOT / p).read_bytes()
        for p in [
            *(STUDY / name for name in INCLUDE),
            Path("LICENSE"),
            Path("studies/telomere/genetics/summary.json"),
            Path("studies/telomere/genetics/sources.py"),
            Path("biotwinbench/simulators/telomere_fibrosis.py"),
            Path("tests/test_telo_fibrosis.py"),
        ]
    }
    files["replay.py"] = (ROOT / STUDY / "replay.py").read_bytes()
    files["README.md"] = b"""# TeloBench research replay

Open [the interactive results](studies/telomere/fibrosis/demo.html) offline.
Read [the study and limitations](studies/telomere/fibrosis/README.md) before running.

Use a fresh Python 3.14 environment, then run from the extracted folder.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_fibrosis
python replay.py
```

The default replay is offline. The optional original-source verification uses about 850 MB and many small indexed requests. Run `python replay.py --sources ~/.cache/telobench-fibrosis --download` and repeat without --download to reuse a verified cache. See the study README for data attribution. No individual records are bundled. The license covers code. Study source terms apply separately.
"""
    for package in (
        "studies",
        "studies/telomere",
        str(STUDY),
        "studies/telomere/genetics",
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
            info = ZipInfo("TeloBench-fibrosis/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
