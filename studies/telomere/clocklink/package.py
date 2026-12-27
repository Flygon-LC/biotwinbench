"""Deterministic standalone study bundle. Explicit allowlist, no input workbooks."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .view import check

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("studies/telomere")
FILES = {
    "clocklink": "PLAN.md SENSITIVITY.md README.md demo.html template.html requirements.txt sources.py replay.py results.json verify.py view.py package.py",
    "reserve": "PLAN.md README.md CHECKS.md checks.py replay.py results.json sources.py requirements.txt BOUND.md PORTABILITY.md portability.json portability.py bound.py bound.json HISTORICAL.md PAIR.md pair.py pair.json TIMING.md timing.py timing.json CLONES.md MISSING.md CLONE_RESULTS.md clones.py clones.json SPECIFICITY.md specificity.json specificity.py CENTER.md center.py center.json",
}
MODS = tuple(FILES)


def build(target):
    check()
    paths = [
        Path("LICENSE"),
        *(BASE / k / f for k, names in FILES.items() for f in names.split()),
        *(Path(f"tests/test_telo_{k}.py") for k in FILES),
        *(Path(f"biotwinbench/simulators/telomere_{k}.py") for k in MODS),
    ]
    files = {str(p): (ROOT / p).read_bytes() for p in paths}
    files["README.md"] = b"""# TeloBench research preview

[Open the interactive demo](studies/telomere/clocklink/demo.html).
[See the full results and replay commands](studies/telomere/clocklink/README.md).
Run commands from this folder. Check file integrity with `sha256sum -c SHA256SUMS`.
No source workbooks, individual forecast tables or credentials are included.
The code license does not apply to third-party publications.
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
            info = ZipInfo("TeloBench-six-pairs/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
