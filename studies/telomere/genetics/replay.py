"""Verify all saved comparisons with local public summary rows or original sources."""

import argparse
import json
import os
from pathlib import Path

PLANS = {
    "PLAN.md": "ab15bf9b3ede8f147e58bbd2fcb4c01cb38ef4f5ce42fb55f8d6bc2c3ca62418",
    "DISCORDANCE.md": "a122b7707b46ac5b71a689e29d85a3260728345a84d05ad0b18f21a8df1f7fe1",
    "summary.json": "63f463bba835fc041040538b071d2f542b911d526b76b434a08c6414d2e4ed95",
}


def pack(data, groups):
    """Project the two CC BY sources. No ST7 rows or individual data."""
    from studies.telomere.genetics import sources as src

    keep = [r for r in data[0][1:] if r[0] in ("TelSeq", "PC1") or r[3] == "rs1609812"]
    keys = {k for r in keep for k in src.keys(r)}

    def trim(rows):
        return {k: rows[k] for k in sorted(rows.keys() & keys)}

    return {
        "attribution": "Burren et al. 2024, ST5 (doi:10.1038/s41588-024-01884-7) and Nakao et al. 2026 (doi:10.5281/zenodo.16689623), CC BY 4.0. Selected rows and columns. See README.md.",
        "uk": [data[0][0], *keep],
        "uk_pcr": trim(data[1]),
        "us": {k: trim(v[0]) for k, v in groups.items()},
        "audit": {k: v[1] for k, v in groups.items()},
    }


def unpack(obj):
    groups = {k: (v, obj["audit"][k]) for k, v in obj["us"].items()}
    return (obj["uk"], obj["uk_pcr"], *groups["EUR"]), groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from studies.telomere.genetics import demo, discordance, evaluate, sources

    root = evaluate.ROOT
    for name, digest in PLANS.items():
        sources.verify(root / name, digest)

    def check(name, value):
        if value != json.loads((root / (name + ".json")).read_text()):
            raise ValueError("Mismatch in " + name)
        print("Verified " + name, flush=True)

    if args.folder:
        cache = args.folder.expanduser().resolve()
        if cache.is_relative_to(root.parents[2]):
            raise ValueError("Use a cache outside the repository")
        sources.inputs(cache, args.download)
        print("Verified six original files. Reading summary associations.", flush=True)
        data = sources.build(cache)
        groups = {"EUR": (data[2], data[3])}
        for group in discordance.EXTRA:
            groups[group] = discordance.build(cache, data, group)
        check("summary", json.loads(json.dumps(pack(data, groups))))
    elif args.download:
        p.error("--download requires a cache folder")
    else:
        print("Using published summary rows. Source orientation checks are archived.")
        data, groups = unpack(json.loads((root / "summary.json").read_text()))
    result = evaluate.study(data)
    check("results", result)
    check("influence", evaluate.influence(data))
    second = discordance.report(data, groups)
    check("discordance", second)
    check("context", discordance.context(data, groups))
    if demo.render() != (root / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    print(
        "Verified demo. Primary pass =",
        result["primary"]["pass"],
        "Discrepancy replicated =",
        second["discrepancy_replicated"],
        "General gain =",
        second["general_gain"],
    )


if __name__ == "__main__":
    main()
