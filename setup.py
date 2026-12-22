"""Minimal setuptools shim so wheels bundle benchmarks/ and spec/ under share/biotwinbench/."""
from pathlib import Path
from setuptools import setup

root = Path(__file__).resolve().parent
data_files: list[tuple[str, list[str]]] = []
for top in ("benchmarks", "spec"):
    base = root / top
    if not base.exists():
        continue
    by_dir: dict[str, list[str]] = {}
    for p in sorted(base.rglob("*")):
        if top == "spec" and "proposals" in p.parts:
            continue
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel_dir = str(Path("share/biotwinbench") / p.parent.relative_to(root))
            by_dir.setdefault(rel_dir, []).append(str(p.relative_to(root)))
    for d, files in sorted(by_dir.items()):
        data_files.append((d, files))

setup(data_files=data_files)
