"""Run donor-held-out forecasts and two external transcript checks."""

import numpy as np

from biotwinbench.simulators import telomere_dynamics as sim

from .sources import PANELS

FOUR = sim.PANEL_NAMES
if tuple(PANELS) != (*FOUR, "cycling"):
    raise ValueError("Unexpected panel order")


def physical(series, target):
    rows = sim.physical_series(series, target)
    groups = [g for g, _, _ in rows]
    lines = np.array([g[0] for g in groups])
    w = sim.weights(groups)
    errors = sim.physical_folds(rows, FOUR)
    result = {}
    for k, err in errors.items():
        by_line = {}
        for line in sorted(set(lines)):
            m = lines == line
            by_line[str(line)] = np.average(err[m] ** 2, weights=w[m])
        result[k] = {"mse": w @ err**2, "mae": w @ abs(err), "by_line": by_line}
    return {
        "n": len(rows),
        "series": len(set(groups)),
        "lines": len(set(lines)),
        "scores": result,
    }


def panels(train, external, extended=False):
    models = {}
    for j in range(4):
        linked = (j, *[k for k in range(4) if k != j])
        methods = {"own": (j,), "cycling": (j, 4), "linked": linked}
        if extended:
            methods["combined"] = (*linked, 4)
            for axis, panel in enumerate(FOUR):
                methods["without_" + panel] = tuple(
                    k for k in linked if k == j or k != axis
                )
        for method, axes in methods.items():
            models[j, method] = sim.dynamics(train, axes)
    report = {}
    for name, visits in external.items():
        series = np.asarray(visits)
        result = {}
        for masked in (False, True):
            scores = {}
            for method in ("last", *methods):
                errors = []
                for i in range(len(series) - 3):
                    row = []
                    for j in range(4):
                        a, b = series[i : i + 2].copy()
                        if masked:
                            b[j] = np.nan
                        if method == "last":
                            pred = a[j] if masked else b[j]
                        else:
                            pred = models[j, method].rollout(a, b, 2)
                        row.append((pred - series[i + 2 : i + 4, j]) ** 2)
                    errors.append(row)
                cells = np.mean(errors, axis=0)
                scores[method] = {
                    "mse": cells.mean(),
                    "by_panel": dict(zip(FOUR, cells.mean(axis=1))),
                    "horizons": cells.mean(axis=0).tolist(),
                    "first": np.mean(errors[0]),
                }
            result["missing" if masked else "full"] = scores
        report[name] = result
    return report
