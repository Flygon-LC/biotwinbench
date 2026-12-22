"""Rebuild the observation vector from the published summaries and existing fixtures.

Run from the repository root with Python -m scripts.build_aging_simulation.
All entries are group statistics. See spec/aging_simulation.md for source details.
"""

import json
from pathlib import Path

from biotwinbench.challenge.aging_program import RNA
from biotwinbench.challenge.aging_simulation import digest
from biotwinbench.simulators.aging_organs import _PWV
from biotwinbench.simulators.aging_rna import load_panel
from biotwinbench.simulators.aging_series import SERIES

ARCHIVE = Path(__file__).resolve().parents[1] / "evals/aging_simulation_v1"


def build():
    # Daniali, Table 1 and Fig 1 results. Means (kb) and positive attrition (bp/y).
    telomere = []
    for length, loss in [(7.02, 26), (8.55, 24), (7.29, 23), (8.18, 25)]:
        telomere.extend([length, 40 * loss / 1000])
    # Mitchell blood estimate, then Blokzijl Fig 1b interval midpoints.
    mutations = [17]
    for low, high in [(26.9, 50.6), (25.8, 43.6), (11.9, 60.1)]:
        mutations.append(round((low + high) / 2, 2))
    mapping = {
        "aorta": "cardiovascular",
        "spleen": "immune_hematopoietic",
        "liver": "metabolic_hepatic",
        "lung": "pulmonary",
        "muscle": "musculoskeletal",
        "colon": "gi_microbiome",
        "skin": "integumentary_sensory",
        "ovary": "reproductive_germline",
    }
    systems = load_panel()["systems"]
    rna = []
    for name in RNA:
        records = systems[mapping[name]]["test"]
        expression = [r["CDKN2A"]["mean"] for r in records]
        rna.extend(v - expression[0] for v in expression[1:])
    # Dodds Table 2 at ten-year intervals, reference at 30.
    grip = []
    for values in ([40, 51, 50, 48, 45, 39, 32], [28, 31, 31, 29, 27, 24, 19]):
        grip.extend(v / values[1] * 100 for i, v in enumerate(values) if i != 1)
    artery = [100 * v / _PWV[2] for i, v in enumerate(_PWV) if i != 2]
    recovery, visits = [], []
    series = {s.id: s for s in SERIES}
    for key, sexes in (
        ("young_mri", [0]),
        ("older_mri", [0]),
        ("donors_ct", [0, 1]),
        ("female_ct", [1]),
        ("male_ct", [0]),
    ):
        s = series[key]
        visits.append(
            {
                "age": s.age,
                "tissue": s.tissue,
                "sexes": sexes,
                "deficit": s.deficit,
                "days": list(s.days),
            }
        )
        pre, post, *later = s.means
        recovery.extend(100 * (v - post) / (pre - post) for v in later)
    packet = json.loads((ARCHIVE / "packet.json").read_bytes())
    if visits != packet["visits"]:
        raise ValueError("Study contexts do not match public packet")
    observed = {
        "telomere": telomere,
        "mutations": mutations,
        "rna": rna,
        "grip": grip,
        "artery": artery,
        "recovery": recovery,
    }
    # Preserve the integer representation of exact whole numbers in the lock.
    observed = {
        key: [int(v) if int(v) == v else v for v in values]
        for key, values in observed.items()
    }
    commitment = json.loads((ARCHIVE / "commitment.json").read_bytes())
    if digest(observed) != commitment["observations_sha256"]:
        raise ValueError("Rebuilt targets differ from the locked digest")
    return observed


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
