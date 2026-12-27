"""Verify table-only estimates against direct least squares on public observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_serial import (
    fit_network,
    loss,
    outcome_loss,
    three_tables,
)
from tests.test_telo_serial import direct

from .region import NETS, panel, residualize
from .sources import HERE


def run(directory):
    values, n = panel(directory)
    (x, d), (u, v) = residualize(values, np.flatnonzero(~n), np.flatnonzero(n))
    source = json.loads((HERE / "tables.json").read_text())
    train, test = [
        three_tables(*(np.array(source[s][k]) for k in ("start", "later", "change")))
        for s in ("train", "test")
    ]
    graphs = list(NETS.values())
    rng = np.random.default_rng(0)
    for _ in range(500):
        graphs.append([e for e in NETS["full"] if rng.random() < 0.5])
    diff = []
    for edges in graphs:
        fit = direct(x, d, edges, 0.01)
        error = (u @ fit.T - v) ** 2
        a = fit_network(train, edges, 0.01)
        diff.append(
            [
                np.max(abs(fit - a)),
                abs(error.mean() - loss(test, a)),
                abs(
                    error[:, 0].mean()
                    - outcome_loss(test, a, 0, source["test"]["other_start_ts_change"])
                ),
            ]
        )
    if not np.all(np.asarray(diff) < 1.0e-8):
        raise ValueError("Individual and table results diverge")
    print(
        f"{len(diff)} direct fits matched. Maximum absolute differences in slopes, joint and T/S errors",
        np.max(diff, axis=0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Run verification (default)"
    )
    run(parser.parse_args().directory)
