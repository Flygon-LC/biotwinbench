"""Omit each masked survey unit once and refit. Descriptive sensitivity only."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from biotwinbench.simulators import aging_feedback as feedback
from scripts import build_aging_telomeres as source


def _omissions(records):
    """Drop one unit and expand weights in its stratum only."""
    units = defaultdict(set)
    for _, _, _, stratum, unit in records:
        units[stratum].add(unit)
    for group, members in units.items():
        if len(members) < 2:
            raise ValueError("Expected at least two units per stratum")
        scale = len(members) / (len(members) - 1)
        for dropped in sorted(members):
            yield [
                (key, age, w if s != group else 0 if u == dropped else w * scale)
                for key, age, w, s, u in records
            ]


def _summarize(values):
    return {
        "min": min(values),
        "max": max(values),
        "lower": sum(v < -1e-12 for v in values),
        "higher": sum(v > 1e-12 for v in values),
        "tied": sum(abs(v) <= 1e-12 for v in values),
    }


def check(directory):
    # Verify all four original digests and reproduce the full-sample fixture.
    panel = source.build(directory)
    if panel != feedback.load_panel():
        raise ValueError("The full-sample means differ from the reference")
    import pandas as pd

    def rows(path, fields):
        data = pd.read_sas(directory / path, format="xport")
        data.columns = data.columns.str.upper()
        return list(data[fields.split()].itertuples(index=False, name=None))

    telo = feedback.validate()["telomeres"]
    diffs = defaultdict(lambda: defaultdict(list))
    counts = {}
    for cycle, (demo, assay) in source.FILES.items():
        records = rows(demo, "SEQN RIDAGEYR WTMEC2YR SDMVSTRA SDMVPSU")
        ratios = rows(assay, "SEQN TELOMEAN")
        counts[cycle] = 0
        for adjusted in _omissions(records):
            counts[cycle] += 1
            changed = {**panel["cycles"], cycle: source.aggregate(adjusted, ratios)}
            for key in ("primary", "reverse", "older", "older_reverse"):
                info = telo[key]
                errors = feedback._compare(
                    changed,
                    telo["features"],
                    info["fit_cycle"],
                    info["test_cycle"],
                    older=key.startswith("older"),
                )["mae"]
                for name in ("age", "original"):
                    diffs[key][name].append(errors["combined"] - errors[name])
    return {
        "scope": "Exploratory differences in MAE after deleting one masked survey unit. Negative favors combined. Range over omissions, no confidence interval.",
        "omissions": counts,
        "combined_minus": {
            k: {name: _summarize(values) for name, values in row.items()}
            for k, row in diffs.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), indent=2, allow_nan=False))
