"""Post-scoring checks comparing the same signals with progressively stronger baselines."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_respiratory import loss, tune

from . import lung as l
from . import sources as s
from .evaluate import clean, interval, pct, resample


def verify():
    if (
        sha256((s.HERE / "CHECKS.md").read_bytes()).hexdigest()
        != "314b8680d798b319285842ad157bb2f09ee3c03c3fffc3f9d8b8a764207935e5"
    ):
        raise ValueError("Changed plan")


def columns(st, gap=None, extra=None):
    if gap is None:
        return {
            "demographics": st.demo,
            "tcell": st.features("immune")[:, :3],
            "immune": st.features("immune"),
        }
    clinical = np.column_stack([st.demo, gap])
    return {
        "clinical": clinical,
        "gap": gap[:, None],
        "immune": np.column_stack([clinical, st.panels[:, :3]]),
        "six": np.column_stack([clinical, extra]),
        "six_main": np.column_stack([clinical, extra, st.panels[:, 5:]]),
        "six_link": np.column_stack([clinical, extra, st.features("link")[:, -3:]]),
        "joint": np.column_stack([clinical, extra, st.panels[:, :3]]),
        "add": np.column_stack([clinical, st.panels]),
        "link": np.column_stack([clinical, st.features("link")[:, 2:]]),
    }


def evaluate(train, tests, pairs, seed):
    st, x = train
    rng = np.random.default_rng(seed)
    designs = {k: l.matrix(st, v) for k, v in x.items()}
    datasets = {
        name: {k: l.matrix(t, f)[0][1] for k, f in cols.items()}
        for name, (t, cols) in tests.items()
    }

    def trial(draw):
        counts = [resample(rng, st)] if draw else None
        b = {k: tune(d, counts)[0] for k, d in designs.items()}
        result = {}
        for name, (t, _) in tests.items():
            w = t.weights(resample(rng, t) if draw else None)
            margins = {k: datasets[name][k] @ coef for k, coef in b.items()}
            losses = {k: np.average(loss(v), weights=w) for k, v in margins.items()}
            gains = {a + "_vs_" + r: pct(losses[a], losses[r]) for a, r in pairs}
            result[name] = {"gains": gains}
            if not draw:
                result[name]["loss"] = losses
                result[name]["concordance"] = {
                    k: l.concordance(v) for k, v in margins.items()
                }
        return result, b["immune"][-3:].tolist()

    result, coefficients = trial(False)
    boot = [trial(True)[0] for _ in range(500)]
    for name in tests:
        result[name]["range"] = {
            key: interval([x[name]["gains"][key] for x in boot])
            for key in result[name]["gains"]
        }
    return {"weights": coefficients, "tests": result}


def run(blood, centers, extras):
    verify()
    lung = {k: (st, columns(st, gap, extras[k])) for k, (st, gap) in centers.items()}
    b = {k: (st, columns(st)) for k, st in blood.items()}
    return clean(
        {
            "blood": evaluate(
                b.pop("28042"),
                b,
                [("immune", "demographics"), ("immune", "tcell")],
                2503,
            ),
            "lung": evaluate(
                lung.pop("freiburg"),
                lung,
                [
                    ("immune", "clinical"),
                    ("immune", "gap"),
                    ("immune", "six"),
                    ("joint", "six"),
                    ("six", "clinical"),
                    ("six", "gap"),
                    ("six_link", "six"),
                    ("six_link", "six_main"),
                    ("link", "add"),
                ],
                2504,
            ),
        }
    )
