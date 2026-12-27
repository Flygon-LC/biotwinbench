"""Recompute paired gain with independent weighted sufficient-statistic solves."""

import math

import numpy as np


def run(data, results):
    out = {}
    for panel, values in data.items():
        target_rows = values["data"]
        train = data["initial"]["data"]
        out[panel] = {}
        for name, col in (("adeno", 8), ("squamous", 10), ("fibrosis", 12)):
            others = [x for x in (8, 10, 12) if x != col]
            errors = {"zero": [], "lung": [], "combined": [], "blood": []}
            for chromosome in sorted({r[1] for r in target_rows}):
                fit = [r for r in train if r[1] != chromosome or panel != "initial"]
                test = [r for r in target_rows if r[1] == chromosome]
                for key, indices in (
                    ("zero", []),
                    ("lung", others),
                    ("combined", others + [7]),
                    ("blood", [7]),
                ):
                    if indices:
                        gram = [
                            [
                                math.fsum(r[j] * r[k] / r[col + 1] ** 2 for r in fit)
                                for j in indices
                            ]
                            for k in indices
                        ]
                        rhs = [
                            math.fsum(r[j] * r[col] / r[col + 1] ** 2 for r in fit)
                            for j in indices
                        ]
                        coeff = np.linalg.solve(gram, rhs)
                    else:
                        coeff = []
                    for r in test:
                        forecast = sum(
                            w * r[k] for w, k in zip(coeff, indices, strict=True)
                        )
                        errors[key].append(((r[col] - forecast) / r[col + 1]) ** 2)
            result = results[panel][name]
            for key, error in errors.items():
                if abs(math.fsum(error) / len(error) - result["error"][key]) > 1e-7:
                    raise ValueError(f"Error audit {panel} {key}")
            diff = [
                x - y for x, y in zip(errors["lung"], errors["combined"], strict=True)
            ]
            gain = 100 * math.fsum(diff) / math.fsum(errors["lung"])
            if abs(result["combined"]["gain"] - gain) > 1e-7:
                raise ValueError("Gain audit")
            # This measures concentration of the result with forecasts fixed.
            order = sorted(target_rows, key=lambda r: r[1])
            top = int(np.argmax(diff))
            worst = int(np.argmin(diff))
            out[panel][name] = {
                "largest_help": order[top][0],
                "largest_harm": order[worst][0],
                "gain_without_best": round(
                    float(
                        100
                        * (math.fsum(diff) - diff[top])
                        / (math.fsum(errors["lung"]) - errors["lung"][top])
                    ),
                    6,
                ),
                "sites_helped": sum(int(x > 0) for x in diff),
            }
    return out
