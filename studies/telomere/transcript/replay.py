"""Verify source digests, rebuild the study and compare all aggregate numbers."""

import argparse
import json
import os
import sys
from pathlib import Path


def matches(x, y):
    """Permit floating-point roundoff only, preserving integer counts and the schema."""
    if isinstance(x, float) and isinstance(y, float):
        return abs(x - y) < 1e-10
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(matches(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(
            matches(a, b) for a, b in zip(x, y, strict=True)
        )
    return x == y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(__file__).resolve().parent
    if root.name == "transcript" and (root / "sources.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")

    import hashlib

    from studies.telomere.transcript import (
        check,
        evaluate,
        late,
        origin,
        sources,
        totals,
    )

    here = Path(sources.__file__).parent
    locks = {
        "CORRELATION.md": "a46b2cdfe5b78a0952538c481f40e341e8799b6d98549353e2f937d5a64833b1",
        "AGE.md": "ed23bf0d28ab8ef56fca75a98eee19d51f944083ea64d06b15536d8c77cd1eb9",
        "WITNESS.md": "bcfc087e50b5c09bb4a8d08c21f98f3afe60af27b2bb1af1decb442fa1880de7",
        "ORIGIN.md": "dd85a1cceedde9d9aa8809b499dcee23069f2dc2478c88140242c6ffc57cd27c",
        "PLAN.md": "51fd8fa121d4323649a83a776bf20ec92e672c03e94f302e0fb986c16a4e872f",
        "TOTALS.md": "ded5e5240d66c884cc35473809c56fecea6e297905eb5f8e4b73aec4deee84a3",
    }
    for name, digest in locks.items():
        if hashlib.sha256((here / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Plan differs")
    sources.verify(folder, args.download)
    print("Five study files verified", flush=True)

    def compare(file, r):
        if not matches(r, json.loads((here / (file + ".json")).read_text())):
            raise ValueError(file + " differs")
        print("Verified", file, flush=True)

    compare("origin", origin.compute(folder, args.download))
    check.audit(folder)
    print("Independent metadata check passed", flush=True)
    compare("totals", totals.compute(folder))
    compare("late", late.compute(folder))
    compare("results", evaluate.compute(folder))


if __name__ == "__main__":
    main()
