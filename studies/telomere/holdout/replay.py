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
    parser.add_argument(
        "--inputs-only",
        action="store_true",
        help="verify study sources and sample coverage",
    )
    parser.add_argument(
        "--full", action="store_true", help="include both CPU XGBoost runs"
    )
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(__file__).resolve().parent
    if root.name == "holdout" and (root / "source.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")

    import hashlib
    from urllib.parse import quote
    from urllib.request import urlopen

    from studies.telomere.holdout import check, evaluate, sensitivity, source

    here = Path(source.__file__).parent
    if (
        hashlib.sha256((here / "PLAN.md").read_bytes()).hexdigest()
        != "5d5effb9d501895071ae86f49f2b347184170ceefe95cd5e9575e46d44597bbe"
    ):
        raise ValueError("Plan differs")
    for path, digest in source.FILES.items():
        dest = folder / Path(path).name
        if args.download and not dest.exists():
            folder.mkdir(exist_ok=True, parents=True)
            link = (
                "https://raw.githubusercontent.com/Jared-Luxton/radiation-therapy-machine-learning/"
                + source.PIN
                + "/"
                + quote(path)
            )
            with urlopen(link, timeout=90) as conn:
                data = conn.read(14_000_000)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Download differs")
            with dest.open("xb") as out:
                out.write(data)
    s, y, *_ = source.load(folder)
    print("Verified five source files and 14 person groups", flush=True)
    if args.inputs_only:
        return

    def compare(file, r):
        if not matches(r, json.loads((here / (file + ".json")).read_text())):
            raise ValueError(file + " differs")
        print("Verified", file, flush=True)

    result = evaluate.evaluate(folder)
    compare("results", result)
    compare("sensitivity", sensitivity.repeat(s, y))
    audit = check.calculate(folder)
    if not matches(
        audit,
        {
            "spot": result["archived_spot"]["r2"],
            "held": {
                k: result["omissions"][str(i)]["omitted"]["r2"]
                for i, k in enumerate(("one", "two", "thr"), 1)
            },
            "worst": 51,
            "misses": 415,
            "floor": 1 - (51 / 1840) ** 2,
        },
    ):
        raise ValueError("Independent score or bound differs")
    print("Independent decimal arithmetic and worst-case bound agree", flush=True)
    if args.full:
        from studies.telomere.holdout import precision, trees

        compare("trees", trees.rerun(s, y))
        compare("precision", precision.stress(s, y))


if __name__ == "__main__":
    main()
