"""Published simple-regression summaries and an independent two-assay check."""

import csv

import numpy as np

from biotwinbench.simulators.telomere_turnover import affine_ceiling, check_ceiling

# Figure 1C, left to right. Read plotted axes. Panel A was NOT used.
RATES = {"pbmc_t": 0.1324, "pbmc_b": 0.0469, "t_b": 0.0176, "t_monocyte": 0.0233}


def load_pairs(root):
    pairs = {}
    with (root / "methodology.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            pair = pairs.setdefault(row["Person"], {})
            k = row["Time"]
            if k in pair:
                raise ValueError("Duplicate visit")
            pair[k] = [float(row["TRF.Mean"]), float(row["qPCR"])]
    if len(pairs) != 20 or not all(set(v) == {"1", "2"} for v in pairs.values()):
        raise ValueError("Paired assay coverage")
    values = np.asarray([[v["1"], v["2"]] for v in pairs.values()])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid assay")
    return values


def analyze(root):
    a = load_pairs(root)
    checks = {}
    for transform, x in [("raw", a), ("log", np.log(a))]:
        for timing, y in [
            ("first", x[:, 0]),
            ("later", x[:, 1]),
            ("change", x[:, 1] - x[:, 0]),
        ]:
            for i, name in enumerate(["trf", "qpcr"]):
                checks[f"{transform}_{timing}_target_{name}"] = check_ceiling(
                    y[:, 1 - i], y[:, i]
                )
    return {
        "baltimore": {
            k: {
                "r_squared": r,
                "nominal": affine_ceiling(r),
                "rounding_upper": affine_ceiling(r + 0.00005),
                "possible_at_five": affine_ceiling(r + 0.00005) >= 5,
            }
            for k, r in RATES.items()
        },
        "direct": checks,
    }
