"""Assignment cost needed to drive a measurement rule down to chance."""

import json
from hashlib import sha256

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp

from .bounds import graph
from .evaluate import HERE, diff, read

PLAN = "04847122c527d132a3610800af9da00f56235399cba419c040be49ec37d2c818"


def curve(x, y, g, h, n, minimum, observed):
    *_, edges, dx, inc = graph(x, g, h, 1.0)
    d = (dx**2).mean(1)
    w = (1 + np.sign(diff(y, edges))) / 2
    if np.any(w == 0.5):
        raise ValueError("Expected no outcome ties in these datasets")
    out = []
    for cap in range(minimum, observed + 1):
        limits = [
            LinearConstraint(inc, ub=1),
            LinearConstraint(np.ones(len(d)), n, n),
            LinearConstraint(w, ub=cap),
        ]
        opt = milp(d, integrality=1, constraints=limits, options={"mip_rel_gap": 0.0})
        if not opt.success:
            raise ValueError("Not optimal")
        use = opt.x > 0.5
        if (
            use.sum() != n
            or len(np.unique(edges[use])) != 2 * n
            or w[use].sum() > cap
            or abs(opt.fun - d[use].sum()) > 1e-7
        ):
            raise ValueError("Invalid matching")
        lp = linprog(
            d,
            A_ub=np.vstack([inc, w]),
            b_ub=np.r_[np.ones(len(x)), cap],
            A_eq=np.ones((1, len(d))),
            b_eq=[n],
        )
        if not lp.success or lp.fun > opt.fun + 1e-7:
            raise ValueError("Invalid bound")
        out.append({"at_most": cap, "cost": float(opt.fun), "relaxed": float(lp.fun)})
    for r in out:
        r["extra_pct"] = 100 * (r["cost"] / out[-1]["cost"] - 1)
    return out


def build(folder, download=False):
    if sha256((HERE / "MARGIN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    ds, _ = read(folder, download)
    bounds = json.loads((HERE / "bounds.json").read_text())
    data = json.loads((HERE / "results.json").read_text())["cohorts"]
    result = {"plan": PLAN}
    for name in ["uk", "spain"]:
        x, y, g, z = (ds[name][i] for i in ("x", "y", "group", "z"))
        if name == "uk":
            k = g > 0
            x, y, g, z = np.c_[x[k, :-1], g[k]], y[k], g[k], z[k]
        else:
            g = x[:, 4] + 2 * x[:, 5] + 4 * x[:, 6]
        a = bounds[name + "_present"]["1"]
        out = curve(
            x,
            y,
            g,
            z > 0,
            a["n"],
            int(a["fewest"][0]),
            data[name + "_present"]["main"]["wins"],
        )
        np.testing.assert_allclose(
            [out[0]["cost"], out[-1]["cost"]], [a["fewest"][1], a["cost"]], atol=1e-7
        )
        result[name] = out
    return result
