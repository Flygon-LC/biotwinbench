"""Fixed primary and sensitivity comparisons. No records leave the replay."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_boundary as m

HERE = Path(__file__).parent


def run(data):
    limits = {}
    for threshold in (5, 10):
        group = {}
        training = m.pairs(data["nanopore"], threshold)
        for panel in ("nanopore", "fiber"):
            src = data[panel]
            cross = panel == "fiber"
            inputs = m.pairs(src, threshold) if cross else training
            _x, y, g, c = inputs
            predictions = m.forecast(training, inputs if cross else None)
            group[panel] = {
                "available": len(src),
                "shared_reads": sum(x[2] for x in src),
                "samples": len(np.unique(g)),
                "ends": len(g),
                "chromosomes": len(np.unique(c)),
                "outcomes": {
                    label: m.report(
                        y[:, i], {k: p[:, i] for k, p in predictions.items()}, g, c
                    )
                    for i, label in enumerate(m.OUTCOMES)
                },
            }
        limits[str(threshold)] = group
    return json.loads(
        json.dumps(
            {
                "cohorts": limits,
                "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
            },
            default=lambda x: x.tolist(),
            allow_nan=False,
        )
    )
