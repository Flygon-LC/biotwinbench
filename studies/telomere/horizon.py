"""Can recent RNA changes correct a longer-range T/S forecast?"""

import numpy as np

from biotwinbench.simulators import telomere_dynamics as sim


def horizon(series, bounds):
    rows = list(sim.windows(series, bounds))
    groups, x, h, y, _ = zip(*rows, strict=True)
    x, y = np.asarray(x), np.asarray(y)
    ids = np.array([line for line, _ in groups])
    lines = sorted(set(ids))
    initial = np.array([g not in groups[:i] for i, g in enumerate(groups)])
    errors = {}
    for line in lines:
        model = sim.TelomereForecast.calibrate(
            [s for s in series if s["line"] != line], bounds
        )
        for i in np.flatnonzero(ids == line):
            for name, value in model.from_state(x[i], h[i]).items():
                if name not in errors:
                    errors[name] = np.full(len(rows), np.nan)
                errors[name][i] = value - y[i]

    def metric(mask):
        w = sim.weights([g for i, g in enumerate(groups) if mask[i]])
        scores = {}
        for name, e in errors.items():
            by_line = {}
            for line in lines:
                idx = ids[mask] == line
                by_line[str(line)] = np.average(e[mask][idx] ** 2, weights=w[idx])
            scores[name] = {"mse": w @ e[mask] ** 2, "by_line": by_line}
        for score in scores.values():
            score["mean_ratio_to_history"] = np.mean(
                [
                    v / scores["history"]["by_line"][line]
                    for line, v in score["by_line"].items()
                ]
            )
        return {"n": int(mask.sum()), "lines": len(lines), "scores": scores}

    return {"all": metric(np.ones(len(rows), bool)), "first": metric(initial)}
