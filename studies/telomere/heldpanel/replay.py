"""Verify archived numbers or rebuild the seven analyses from public files."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import evaluate, reverse, stress, transfer
from .evaluate import HERE

MODULES = {
    "results": (evaluate, "PLAN"),
    "transfer": (transfer, "TRANSFER"),
    "stress": (stress, "STRESS"),
    "reverse": (reverse, "REVERSE"),
}
OTHERS = ("gaptrf", "apbtransfer", "weightlink")


def compare(a, b, path="scores"):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            compare(a[k], b[k], f"{path}.{k}")
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{path}.{i}")
        return
    if (
        type(a) is float
        and type(b) is float
        and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)
    ):
        return
    if type(a) is not type(b) or a != b:
        raise ValueError(f"Mismatch at {path}")


def verify():
    pins = json.loads((HERE / "checks.json").read_text())
    for name, pin in pins.items():
        if sha256((HERE / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"Changed file {name}")
    for k, (_, plan) in MODULES.items():
        doc = json.loads((HERE / f"{k}.json").read_text())
        if doc["plan"] != pins[plan + ".md"]:
            raise ValueError(f"Changed plan {plan}")
    from . import view

    if (HERE / "demo.html").read_text() != view.render():
        raise ValueError("Demo differs from results")


def companions(cache, download):
    # The same source supplement supplies the controls and the separate time series.
    import shutil

    from ..apbtransfer import replay as apb
    from ..gaptrf import replay as gap
    from ..weightlink import evaluate as weight
    from .sources import check_cache

    cache = check_cache(cache, download)
    dest = cache / "source.xlsx"
    if dest.is_symlink():
        raise ValueError("Cache symlink")
    if not dest.exists():
        with (cache / "t12.xlsx").open("rb") as a, dest.open("xb") as b:
            shutil.copyfileobj(a, b)
    for k, fn in zip(
        OTHERS,
        (lambda p, d: gap.run(gap.load(p, d)), apb.run, weight.build),
        strict=True,
    ):
        result = fn(cache, download)
        actual = json.loads(
            evaluate.encode(result),
            parse_float=(lambda n: round(float(n), 6)) if k == "gaptrf" else float,
        )
        compare(actual, json.loads((HERE.parent / k / "results.json").read_text()), k)
        print(f"{k} reproduced", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--all", action="store_true", help="Also rebuild the three companion studies"
    )
    opts = parser.parse_args()
    if not opts.cache and (opts.download or opts.all):
        parser.error("Name a private cache outside the checkout")
    verify()
    print("Verified archives, plans and demo", flush=True)
    if opts.cache:
        for key, (module, _) in MODULES.items():
            compare(
                json.loads(evaluate.encode(module.run(opts.cache, opts.download))),
                json.loads((HERE / f"{key}.json").read_text()),
                key,
            )
            print(f"{key} reproduced", flush=True)
        if opts.all:
            companions(opts.cache, opts.download)


if __name__ == "__main__":
    main()
