"""Verify source digests, rebuild the study and compare all aggregate numbers."""

import argparse
import json
import os
import sys
from pathlib import Path


def matches(x, y):
    """Permit floating-point roundoff only, preserving integer counts and the schema."""
    if isinstance(x, float) and isinstance(y, float):
        return abs(x - y) < 1e-8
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
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(__file__).resolve().parent
    if root.name == "response" and (root / "public.py").exists():
        root = root.parents[2]
    sys.path.insert(0, str(root))
    folder = args.folder.expanduser().resolve()
    if folder.is_relative_to(root):
        raise ValueError("Use a private cache outside this project")

    import subprocess
    import tempfile

    from studies.telomere.response import alignment, evaluate, external, public, timing

    here = Path(public.__file__).resolve().parent
    plans = {
        "BLEND.md": "0927a32626655ec7942e90fa26a6affb6731aac54105b1bcbe3aabd578961d17",
        "PLAN.md": "bed3d1a3120c38e5cf2e9a5c300c8fedea23358ea10c653b1acab8d6e0d96602",
        "COVERAGE.md": "e123119ef26107a3916a48a57aaddda7a68e39bb19e5178e65e9acb611dda1f5",
        "TRANSFER.md": "0b24d87e8b9e534616b0cb1659f1e2df60d074d08094ad690dd055a65e1bbeb0",
        "TIMING.md": "3d8b869adafe43b48fd9ae9e343868f76ee52b7bf4e5c1b79a15d67c34a1c327",
        "ALIGNMENT.md": "95bb3e100de46e2be14a7e2d182362c18a96767e0d0e11ade121d1d40ca56524",
        "DISJOINT.md": "b14632ebc1158f7873676762edc95e7d49dc08eee5f57a0b0e3d0ad7a685421e",
    }
    for name, pin in plans.items():
        if public.digest(here / name) != pin:
            raise ValueError("Study plan differs")
    public.verify(folder, args.download)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:

        def r(script, *dirs):
            return subprocess.check_output(
                [args.rscript, "--vanilla", str(here / script), *map(str, dirs)],
                text=True,
            )

        counts = r("extract.R", folder, tmp)
        if counts.split() != (here / "counts.txt").read_text().split():
            raise ValueError("Study inventory changed")
        print("Verified study inventory", flush=True)
        values = r("audit.R", tmp).splitlines()
        record = json.loads((here / "alignment.json").read_text())["original"]
        for row, key, num, p in zip(
            values, ["control", "fit"], [7, 13], [1.0, 0.1], strict=True
        ):
            expected = [num, p, record[key]["total"], record[key]["within"]]
            if any(
                abs(float(a) - b) > 1e-10
                for a, b in zip(row.split(), expected, strict=True)
            ):
                raise ValueError("Independent R refit differs")
        print("Verified separate R refit", flush=True)
        for key, run in [
            ("results", evaluate.run),
            ("transfer", external.compare),
            ("timing", timing.score),
            ("alignment", alignment.compute),
        ]:
            actual = json.loads(json.dumps(run(tmp), allow_nan=False))
            if not matches(json.loads((here / (key + ".json")).read_text()), actual):
                raise ValueError(key + " differs")
            print("Verified", key, flush=True)


if __name__ == "__main__":
    main()
