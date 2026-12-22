"""Procedural challenge track. Keep the original, fixed benchmark rounds reproducible."""

from dataclasses import dataclass, field


@dataclass
class Case:
    """One numeric inverse problem. Only prompt and observations go to the solver.

    Each row in train is (features, targets). The targets and query are for
    generic regression baselines and need only cover a meaningful subset of
    values. Non-regressed keys are filled correctly by the auditor.
    """

    id: str
    layer: str
    prompt: str
    observations: dict
    values: dict[str, float]
    tolerances: dict[str, float]
    recovered: dict[str, float]
    shortcut: dict[str, float]
    train: list[tuple[list[float], dict[str, float]]] = field(default_factory=list)
    query: list[float] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    scope: str = "mathematical-model-property"
    task_type: str = "numeric_table"
    gold_extra: dict = field(default_factory=dict)
    controls_extra: dict[str, dict[str, float]] = field(default_factory=dict)
