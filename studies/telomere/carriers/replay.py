"""Rebuild the study from five checksummed public sources."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from studies.telomere.carriers import demo, evaluate, genes, robust, sources, sparse

    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(sources.ROOT.parents[2]):
        raise ValueError("Choose a cache outside the checkout")
    sources.verify(
        sources.ROOT / "ROBUST.md",
        "4b3c2a0533d7418763a0cc92e1989c4f6a015b31e7dd256b63bc1b3c3ffe640d",
    )
    panel = sources.read(folder, args.download)
    print("Verified sources and matched", len(panel), "diagnoses", flush=True)

    def check(name, obj):
        if obj != json.loads((sources.ROOT / (name + ".json")).read_text()):
            raise ValueError("Mismatch in " + name)
        print("Verified", name, flush=True)

    check("results", evaluate.study(panel))
    check("sparse", sparse.study(panel, folder))
    check("robust", robust.study(panel))
    check("genes", genes.study(folder))
    if (sources.ROOT / "demo.html").read_text() != demo.render():
        raise ValueError("Demo mismatch")
    print("Verified demo")


if __name__ == "__main__":
    main()
