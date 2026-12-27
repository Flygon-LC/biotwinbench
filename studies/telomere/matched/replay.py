"""Reproduce the four comparisons and the reference figure check."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"
    import json

    from studies.telomere.matched import compare, copies, shape, shift, study, third

    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(study.HERE.parents[2]):
        raise ValueError("Use a cache outside the project")
    folder.mkdir(parents=True, exist_ok=True)

    def check(key, v):
        if v != json.loads((study.HERE / (key + ".json")).read_text()):
            raise ValueError("Mismatch in " + key)
        print("Verified " + key, flush=True)

    a, b = study.load(folder, args.download)
    _, d = study.others(folder, args.download)
    check("results", study.run(a, b, d))
    check("shift", shift.run(a, b, d))
    pair = copies.load_pairs(folder, args.download)
    check("copies", copies.run(pair))
    check("shape", shape.run(pair))
    pixels = third.pixels(folder, args.download)
    check("third", third.run(pair, pixels))
    check("panels", third.other_panel(pair, folder))
    check("compare", compare.run(pair, pixels))
    from studies.telomere.matched.demo import render

    if render() != (study.HERE / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    print("Verified demo")


if __name__ == "__main__":
    main()
