"""Create an allowlisted standalone bundle with reproducible timestamps."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import view

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("studies/telomere/cardiorenal")
FILES = [
    "README.md",
    "CHALLENGE.md",
    "GRAZ.md",
    "KIDNEY.md",
    "PLAN.md",
    "TREES.md",
    "analysis.py",
    "challenge.py",
    "graz.py",
    "kidney.py",
    "package.py",
    "replay.py",
    "sensitivity.py",
    "sources.py",
    "trees.py",
    "verify.py",
    "view.py",
    "results.json",
    "demo.html",
    "template.html",
    "requirements.txt",
]
MARROW = ["README.md", "requirements.txt", "replay.py", "sources.py", "results.json"]


def build(target):
    view.check()
    paths = [
        Path("LICENSE"),
        Path("biotwinbench/simulators/telomere_cardiorenal.py"),
        Path("tests/test_telo_cardiorenal.py"),
        *(BASE / f for f in FILES),
        *(BASE.parent / "marrow" / f for f in MARROW),
        *(
            Path("tests") / f"test_telo_{stem}.py"
            for stem in ("kidney", "crtrees", "marrow")
        ),
    ]
    files = {str(p): (ROOT / p).read_bytes() for p in paths}
    files["README.md"] = b"""# TeloBench research replay

[Open the interactive comparison](studies/telomere/cardiorenal/demo.html)
or [read the study and reproduce all scores](studies/telomere/cardiorenal/README.md).
Run commands from this directory. Check file integrity with `sha256sum -c SHA256SUMS`.
The bundle includes summaries and code. You can download the public sources directly from their publishers.
Run the source replay with a private local cache as described in the study README.
The code license does not apply to third-party publications or data.
"""
    for folder in (
        "studies",
        "studies/telomere",
        str(BASE),
        str(BASE.parent / "marrow"),
        "tests",
        "biotwinbench",
        "biotwinbench/simulators",
    ):
        files[folder + "/__init__.py"] = b""
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    with ZipFile(target, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo("TeloBench-cardiorenal/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
