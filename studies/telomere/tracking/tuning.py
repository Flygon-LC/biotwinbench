"""Secondary stress check with independently tuned no-source targets."""

import argparse
import hashlib
import json
from pathlib import Path

from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.tissues.sources import load as load_gtex
from studies.telomere.tissues.sources import verify

from .evaluate import HERE
from .precision import one
from .sources import FILES, IA, iowa, oral

PLAN = "bc457a4f8041477c0fc9aa075b106b837c804e256451f200a78441c806436e35"


def study(folder):
    if hashlib.sha256((HERE / "TUNING.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    verify(folder, False, {IA: FILES[IA]})
    train, _, _ = load_gtex(folder)
    rho = pooled_correlation(Calibration.fit(train, True), train)
    panels = iowa(folder / IA)
    panels.update(oral(folder / IA))
    return {
        "plan": PLAN,
        **{k: one(*v, rho, k == "blood", tuned=True) for k, v in panels.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = json.dumps(clean(study(o.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "tuning.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Tuning comparison changed")
        print("Tuning comparison matches.")
    else:
        path.write_text(body)
