"""Loaders for BioTwinBench suites, data assets, and the 7-layer registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    pkg_parent = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_parent,
        pkg_parent / "share" / "biotwinbench",
        Path(sys.prefix) / "share" / "biotwinbench",
        Path(sys.base_prefix) / "share" / "biotwinbench",
        Path.cwd(),
    ]
    for c in candidates:
        if (c / "benchmarks").is_dir() and (c / "spec" / "registry.json").is_file():
            return c
    return candidates[0]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_registry(root: Path | None = None) -> dict[str, Any]:
    base = root or repo_root()
    return load_json(base / "spec" / "registry.json")


def discover_suites(root: Path | None = None) -> dict[str, Path]:
    base = root or repo_root()
    bench_dir = base / "benchmarks"
    found: dict[str, Path] = {}
    if not bench_dir.exists():
        return found
    for suite_file in sorted(bench_dir.glob("*/suite.json")):
        data = load_json(suite_file)
        sid = data.get("suite_id", suite_file.parent.name)
        found[sid] = suite_file
    return found


def load_suite(suite_id_or_path: str | Path, root: Path | None = None) -> tuple[dict[str, Any], Path]:
    p = Path(suite_id_or_path)
    if p.is_file():
        return load_json(p), p.parent
    suites = discover_suites(root)
    if str(suite_id_or_path) in suites:
        sf = suites[str(suite_id_or_path)]
        return load_json(sf), sf.parent
    raise FileNotFoundError(f"Unknown BioTwinBench suite: '{suite_id_or_path}'. Available: {sorted(suites)}")
