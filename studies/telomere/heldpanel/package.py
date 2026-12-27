"""Deterministic standalone study bundle. Explicit allowlist, no input workbooks."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .replay import verify

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("studies/telomere")
FILES = {
    "heldpanel": "CHALLENGE.md challenge.py PLAN.md TRANSFER.md STRESS.md REVERSE.md README.md requirements.txt demo.html template.html checks.json results.json lipo.json limits.json stress.json reverse.json transfer.json evaluate.py package.py replay.py reverse.py sources.py stress.py transfer.py view.py",
    "gaptrf": "PLAN.md FOLLOWUP.md README.md requirements.txt results.json replay.py source.py",
    "apbtransfer": "PLAN.md README.md results.json evaluate.py sources.py replay.py",
    "weightlink": "PLAN.md README.md results.json requirements.txt evaluate.py sources.py",
}
MODS = ("heldpanel", "gaptrf", "weightlink", "external", "clinical")


def build(target):
    verify()
    paths = [
        Path("LICENSE"),
        *(BASE / k / f for k, names in FILES.items() for f in names.split()),
        *(Path(f"tests/test_telo_{k}.py") for k in FILES),
        *(Path(f"biotwinbench/simulators/telomere_{k}.py") for k in MODS),
    ]
    files = {str(p): (ROOT / p).read_bytes() for p in paths}
    files["README.md"] = b"""# TeloBench research preview

[Open the offline demo](studies/telomere/heldpanel/demo.html) in a browser.
[Read the analysis, limitations and replay instructions](studies/telomere/heldpanel/README.md).
The three companion studies use the same Python environment. Run commands from this folder.
Use `sha256sum -c SHA256SUMS` to check file integrity. No API keys required.
No source workbooks are bundled. The code license does not apply to third-party publications.
"""
    for folder in [
        "studies",
        str(BASE),
        "tests",
        "biotwinbench",
        "biotwinbench/simulators",
        *(str(BASE / k) for k in FILES),
    ]:
        files[folder + "/__init__.py"] = b""
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    with ZipFile(target, "w") as out:
        for name, data in sorted(files.items()):
            info = ZipInfo("TeloBench-heldpanel/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
