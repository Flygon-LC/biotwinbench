"""Repeat the analyses. With --sources, also check the original public input bytes."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.sources:
        parser.error("--download needs --sources PATH")
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[key] = "1"
    os.umask(0o077)
    from studies.telomere.fibrosis import (
        audit,
        demo,
        direction,
        evaluate,
        holdout,
        replication,
        selection,
        sources,
    )

    root = sources.ROOT

    def verify(label, d):
        if json.loads((root / (label + ".json")).read_text()) != d:
            raise ValueError(f"Mismatch in {label}")
        print("Verified", label, flush=True)

    if args.sources:
        from shutil import copyfileobj
        from urllib.request import urlopen

        from studies.telomere.genetics import sources as g

        folder = args.sources.expanduser().resolve()
        if folder.is_relative_to(root.parents[2]):
            raise ValueError("Choose a cache outside the checkout")
        folder.mkdir(parents=True, exist_ok=True)
        if args.download:
            files = {k: g.FILES[k] for k in (g.ST5, g.ST7, g.US, g.UK)}
            files["codd.xlsx"] = (
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC8492471.1/41588_2021_944_MOESM4_ESM.xlsx",
                "0bcec2537b7eea0a01e40c7b0b55a47e78d1b977b84793f827bed80cbd2b109f",
            )
            files["chain.gz"] = (
                holdout.CHAIN,
                "3830230bea2d5850e61b088edb25ec667eeb08df555a53ec3ac25c2a3542302d",
            )
            for name, (url, sha) in files.items():
                target = folder / name
                if not target.exists():
                    tmp = folder / (name + ".partial")
                    with (
                        urlopen(url, timeout=180) as response,
                        tmp.open("wb") as output,
                    ):
                        copyfileobj(response, output)
                    g.verify(tmp, sha)
                    tmp.replace(target)
        for name in (g.ST5, g.ST7, g.US, g.UK):
            g.verify(folder / name, g.FILES[name][1])
        original, _ = sources.candidates()
        rows, uk, us, checks = g.build(folder)
        st = [rows[0]] + [
            r for r in rows[1:] if r[0] in ("PC1", "TelSeq") or r[3] == "rs1609812"
        ]
        if (
            json.loads(json.dumps(st)) != original["uk"]
            or checks != original["audit"]["EUR"]
        ):
            raise ValueError("ST5 or allele audit changed")
        for raw, table in [(us, original["us"]["EUR"]), (uk, original["uk_pcr"])]:
            keys = {uid for r in st[1:] for uid in g.keys(r)}
            if {k: list(raw[k]) for k in raw.keys() & keys} != table:
                raise ValueError("Assay summary mismatch")
        verify("usa", selection.rebuild(folder))
        verify("fresh", holdout.rebuild(folder))
        verify("screen", direction.rebuild(folder))
        for name, id in evaluate.TRAITS.items():
            verify(name, sources.extract(folder, id, args.download))
        for name, id in [("clinical", 90984755), ("ehr", 90399720)]:
            if name == "ehr":
                verify(name, sources.extract(folder, id, args.download))
            for mode in ["usa", "fresh", "screen"]:
                verify(
                    mode + "_" + name,
                    sources.extract(
                        folder,
                        id,
                        args.download,
                        **{"us" if mode == "usa" else mode: True},
                    ),
                )
    for name in evaluate.TRAITS:
        verify(name + "_results", evaluate.study(name))
    verify("replication", replication.study())
    verify("usa_results", replication.study(True))
    verify("holdout", {"clinical": holdout.study(), "ehr": holdout.study(True)})
    verify("audit", audit.study())
    verify("direction", {"clinical": direction.study(), "ehr": direction.study(False)})
    if (root / "demo.html").read_text() != demo.render():
        raise ValueError("Demo mismatch")
    print("Verified demo")


if __name__ == "__main__":
    main()
