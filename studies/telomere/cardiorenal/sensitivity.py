"""After scoring, challenge the gain with matched shrinkage and training omissions."""

import numpy as np

from biotwinbench.simulators.telomere_cardiorenal import PENALTIES, forecast, tune

from .sources import YEARS


def robustness(panels):
    a, *tests = panels
    models = ["routine", "cystatin", "cardiac", "joint", "joint_ts"]

    def score(keep, penalty=None):
        result = {}
        for mode in models:
            x = a.x[keep]
            y = a.y[keep, 1]
            reg = penalty if penalty is not None else tune(x, y, a.unit[keep], mode)
            for year, b in zip(YEARS[1:], tests, strict=True):
                if mode == "joint_ts" and year == 2003:
                    continue
                err = forecast(x, y, np.ones(len(y)), b.x, mode, reg) - b.y[:, 1]
                result.setdefault(str(year), {})[mode] = np.mean(err**2)
        return result

    grid = {str(p): score(np.ones(len(a.x), bool), p) for p in PENALTIES}
    # Remove each development sampling unit, reconstruct folds, choose all penalties anew.
    refits = [score((a.unit != unit).any(axis=1)) for unit in np.unique(a.unit, axis=0)]
    omitted = {}
    for year in refits[0]:
        for model, control in [
            ("joint", "routine"),
            ("joint", "cystatin"),
            ("joint", "cardiac"),
            ("joint_ts", "joint"),
        ]:
            if model not in refits[0][year]:
                continue
            group = np.array(
                [100 * (1 - r[year][model] / r[year][control]) for r in refits]
            )
            omitted.setdefault(year, {})[model + "_vs_" + control] = {
                "n": len(group),
                "positive": int(sum(group > 0)),
                "range": [min(group), max(group)],
            }
    return {"shared_penalties": grid, "retuned_omissions": omitted}
