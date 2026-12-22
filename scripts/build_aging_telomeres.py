"""Rebuild the aggregate NHANES T/S fixture. See spec/aging_telomeres.md."""

import argparse
import hashlib
import json
import math
from pathlib import Path

FILES = {
    "1999-2000": ("DEMO.xpt", "TELO_A.xpt"),
    "2001-2002": ("DEMO_B.xpt", "TELO_B.xpt"),
}
SHA256 = {
    "DEMO.xpt": "a17bd1ebfd6007b8dc93f16259cb090678eb6c467a39363b7e932bba15febf89",
    "DEMO_B.xpt": "6458dc2307cee244ab6ba26f70ec78c7b842ffc68e668bc43f0ab6b9737937d9",
    "TELO_A.xpt": "bec51976c0a481f5f7bb1a27a16a08a8e89233bde4bd7d86c3d049b20ce51590",
    "TELO_B.xpt": "7ba268a802a923df845c0c2947b3acedac9dc23f793ad6196c3c92f02ae2484e",
}


def aggregate(demographics, assays):
    """Link within one cycle, preserving each eligible participant exactly once."""
    participants = {}
    for key, age, weight in demographics:
        if not math.isfinite(key) or key in participants:
            raise ValueError("Invalid or duplicate demographics identifier")
        participants[key] = age, weight

    seen = set()
    groups = {start: [] for start in range(20, 80, 10)}
    for key, ratio in assays:
        if key not in participants or key in seen:
            raise ValueError("Unmatched or duplicate assay identifier")
        seen.add(key)
        age, weight = participants[key]
        if not 20 <= age < 80 or not all(
            math.isfinite(x) and x > 0 for x in (weight, ratio)
        ):
            continue
        groups[int(age) // 10 * 10].append((ratio, weight))

    results = []
    for start, values in groups.items():
        if not values:
            raise ValueError(f"No eligible observations for ages {start}–{start + 9}")
        total = math.fsum(w for _, w in values)
        mean = math.fsum(r * w for r, w in values) / total
        results.append({"start_age": start, "n": len(values), "mean": round(mean, 12)})
    return results


def build(directory):
    for name, digest in SHA256.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected file digest for {name}")

    import pandas as pd  # Only the maintainer's XPT import requires pandas.

    def rows(name, columns):
        data = pd.read_sas(directory / name, format="xport")
        data.columns = data.columns.str.upper()
        return data[columns].itertuples(index=False, name=None)

    return {
        "source": "CDC NHANES, leukocyte telomere T/S ratio, two-year MEC weights",
        "cycles": {
            cycle: aggregate(
                rows(demo, ["SEQN", "RIDAGEYR", "WTMEC2YR"]),
                rows(assay, ["SEQN", "TELOMEAN"]),
            )
            for cycle, (demo, assay) in FILES.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(build(parser.parse_args().directory), indent=2, allow_nan=False))
