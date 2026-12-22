"""Procedural discovery track. The static benchmark retains its own historical grader."""

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Suite:
    name: str
    source: str
    layer: str
    objective: str

    @property
    def engine(self):
        return import_module(f".{self.source}", __name__)


SUITES = {
    "blackbox": Suite("BlackBoxBioBench", "inference", "L6", "Infer hidden dynamics under a query budget"),
    "future": Suite("FutureBioBench", "cohorts", "L5", "Forecast a later cohort from an earlier one"),
    "wholehuman": Suite("WholeHumanBench", "cohorts", "L5", "Predict coupled trajectories and tradeoffs"),
    "causal": Suite("CausalAgingBench", "evidence", "L5", "Recover effects under confounding"),
    "population": Suite(
        "PopulationTwinBench", "cohorts", "L5", "Forecast population shifts and rare tails"
    ),
    "marathon": Suite(
        "DiscoveryMarathonBench", "inference", "L6", "Plan with delays and persistent history"
    ),
    "replication": Suite("ReplicationBench", "evidence", "L6", "Recompute and audit reported findings"),
    "unknowns": Suite(
        "UnknownUnknownsBench", "evidence", "L6", "Detect non-identifiability and request evidence"
    ),
    "multimodal": Suite(
        "MultimodalAgingBench", "evidence", "L6", "Reconcile image, temporal and contextual evidence"
    ),
    "theory": Suite("TheoryBench", "inference", "L6", "Submit a predictive model for hidden tests"),
}
TIERS = ("discovery", "research", "breakthrough")
FORMS = ("A", "B")
SLOTS = range(30)
PROTOCOL = "discovery-1"


def catalog():
    return [
        {"id": f"{key}-{i + 1:02d}", "suite": key, "index": i, "tier": TIERS[i // 10]}
        for key in SUITES
        for i in SLOTS
    ]


STRESS = {"wholehuman", "population", "blackbox", "theory", "replication", "causal", "unknowns"}


def engine_for(suite, stress=False):
    spec = SUITES[suite]
    if stress and suite in STRESS:
        return import_module(f".{spec.source}_stress", __name__)
    return spec.engine
