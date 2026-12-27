"""Reproduce every comparison and the demo using pinned public study inputs."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import json

    from studies.telomere.kinetics import (
        audit,
        curve,
        demo,
        evaluate,
        limit,
        memory,
        oracle,
        sources,
    )

    root = evaluate.ROOT
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root.parents[2]):
        raise ValueError("Use a cache outside the project")

    def verify(name, value):
        if value != json.loads((root / (name + ".json")).read_text()):
            raise ValueError("Mismatch in " + name)
        print("Verified " + name, flush=True)

    data = sources.read(folder, args.download)
    verify("results", evaluate.study(data))
    hg, donors = sources.others(folder, args.download)
    verify("limit", limit.run(data, hg, donors))
    verify("audit", audit.run(data, hg, donors))
    verify("oracle", oracle.run(data, hg, donors))
    verify("memory", memory.run(data, donors))
    verify("curve", curve.profile(data))
    if demo.render() != (root / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    print("Verified offline demo")


if __name__ == "__main__":
    main()
