"""Reproduce aggregate forecasts and diagnostics from a private local cache."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.error import URLError

import numpy as np

from studies.telomere.marrow import replay as marrow
from studies.telomere.marrow import sources as articles

from . import analysis, challenge, graz, kidney, sensitivity, sources, trees

HERE = Path(__file__).resolve().parent
PAPERS = {
    "PMC12876334.1.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC12876334.1/PMC12876334.1.xml",
        "1dc0e65b3383b858d5ce9c8958e4389f2f5b83c956d1f4c025c7b7eb79cb73ce",
    )
}
FILES = {**sources.FILES, **sources.CHALLENGE, **PAPERS, **graz.FILE, **articles.FILES}


def fetch(folder):
    def one(name):
        for i in range(3):
            try:
                sources.verify(folder, True, {name: FILES[name]})
                return
            except (URLError, TimeoutError):
                if i == 2:
                    raise
                time.sleep(2**i)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, FILES))


PLANS = {
    "PLAN.md": "118f6b7205429286745e525d2530e83c4f73e3964a22c02b4d71346b0cf8fa79",
    "CHALLENGE.md": "c086e402a06387f50b28d3e9ef66cb4e6fa7b002e4939d512a4327762d31d5b8",
    "TREES.md": "bff0ccdbb26faeeab61fe58162435a1c78c5dfd48c627c8dcea50b499656c4c4",
    "GRAZ.md": "8f5b61f328cf7425631492ab14a1315d9eaaf05ec9cfada33fb74db8b6d3d8c1",
}


def describe(panels):
    return {
        str(year): {
            "eligible": int(p.eligible),
            "n": len(p.x),
            "events": p.y.sum(axis=0).astype(int),
            "units": len(np.unique(p.unit, axis=0)),
        }
        for year, p in zip(sources.YEARS, panels, strict=True)
    }


def metadata(folder):
    for name, digest in PLANS.items():
        content = (HERE / name).read_bytes()
        if name == "CHALLENGE.md":
            # The dated correction was prepended after the initial design was frozen.
            content = content.split(b"\n\n", 1)[-1]
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Plan changed {name}")
    sources.verify(folder, files=FILES)
    if (
        marrow.render(marrow.summarize(articles.analyze(folder)))
        != (HERE.parent / "marrow/results.json").read_text()
    ):
        raise ValueError("Marrow replay differs")
    screening = sources.load(folder, screening=True)
    controls = {}
    for mode in ("routine", "joint"):
        models, _ = analysis.compare(screening, analysis.boot(screening, 1), mode)
        controls[mode] = np.array([m["mse"] for m in models])
    return {
        "plans": PLANS,
        "panel": describe(sources.load(folder)),
        "kidney": kidney.analyze(),
        "screening_age": {
            "panel": describe(screening),
            "gains_pct": 100 * (1 - controls["joint"] / controls["routine"]),
        },
    }


def run(task, folder):
    p = sources.load(folder)
    if task == "main":
        return analysis.primary(p)
    if task == "stress":
        return analysis.stress(p)
    if task == "tree":
        return trees.analyze(p)
    expanded = sources.load(folder, extended=True)
    if task == "graz":
        return graz.analyze(expanded, folder)
    if task == "challenge":
        return challenge.analyze(p, expanded, sources.load(folder, older=True))
    if task == "omissions":
        return {
            "regular": sensitivity.robustness(p),
            "expanded": sensitivity.robustness(expanded),
        }
    raise ValueError("Unknown task")


def render(results):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list, np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), 8)
        if isinstance(x, np.integer):
            return int(x)
        return x

    return json.dumps(clean(results), sort_keys=True, allow_nan=False, indent=2) + "\n"


TASKS = ("main", "challenge", "omissions", "graz", "stress", "tree")


def verify(folder, download=False, jobs=1):
    from concurrent.futures import ProcessPoolExecutor

    if download:
        fetch(folder)
    results = metadata(folder)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {t: pool.submit(run, t, folder) for t in TASKS}
        for name, job in pending.items():
            results[name] = job.result()
            print("Rebuilt", name, flush=True)
    if render(results) != (HERE / "results.json").read_text():
        raise ValueError("Results changed. Inspect model fits and dependencies.")
