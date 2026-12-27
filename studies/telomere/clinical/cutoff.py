"""Post-scoring comparison with the test paper's hard cutoff, in Brier units."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from .evaluate import HERE, clean, prepare
from .relapse import additional
from .sources import load


def differences(train, test):
    x, y, w = prepare(train, "assay", 0, "main")
    z, t, _ = prepare(test, "assay", 0, "main")
    columns = [*range(7), 8, 9]
    p = sim.fit(x[:, columns], y, w).probability(z[:, columns])
    # A positive difference favors the model. Avoid dividing by zero for
    # resamples with no errors from the published cutoff.
    return np.mean(((test[:, 7] > 1).astype(float) - t) ** 2 - (p - t) ** 2)


def run(folder, download):
    a, b = load(folder, download)
    _, late, unpaired, _ = additional(folder, download)
    rng = np.random.default_rng(736)

    def sample(data):
        return data[rng.integers(len(data), size=len(data))]

    out = {}
    for label, test in [("diagnosis", b), ("relapse", late), ("unpaired", unpaired)]:
        draws = [differences(sample(a), sample(test)) for _ in range(2000)]
        out[label] = {
            "n": len(test),
            "cutoff_minus_linked": differences(a, test),
            "range": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    target = HERE / "cutoff.json"
    if args.check:
        if content != target.read_text():
            raise SystemExit("Cutoff comparison changed")
        print("Cutoff comparison reproduced.")
    else:
        target.write_text(content)
