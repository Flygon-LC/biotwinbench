"""Minimal setuptools shim so wheels bundle benchmarks, specifications and the 3.0 archive under share/biotwinbench/."""

import json
from pathlib import Path

from setuptools import setup

root = Path(__file__).resolve().parent
archive = root / "evals/transfer_v3"
published = {
    "INSTRUCTIONS.md",
    "LEADERBOARD.md",
    "starter.json",
    "packet.json",
    "commitment.json",
    "manifest.json",
    "moments.json",
    "results.json",
    "diagnostics.json",
    "paired.json",
}
if (archive / "manifest.json").is_file():
    frozen = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    published.update(
        f"submissions/{s}.json" for s, sha in frozen["files"].items() if sha
    )

data_files: list[tuple[str, list[str]]] = []
for top in ("benchmarks", "spec", "evals/transfer_v3"):
    base = root / top
    if not base.exists():
        continue
    by_dir: dict[str, list[str]] = {}
    for p in sorted(base.rglob("*")):
        if base == archive and (
            p.relative_to(archive).as_posix() not in published or p.is_symlink()
        ):
            continue
        if top == "spec" and "proposals" in p.parts:
            continue
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel_dir = str(Path("share/biotwinbench") / p.parent.relative_to(root))
            by_dir.setdefault(rel_dir, []).append(str(p.relative_to(root)))
    for d, files in sorted(by_dir.items()):
        data_files.append((d, files))

setup(data_files=data_files)
