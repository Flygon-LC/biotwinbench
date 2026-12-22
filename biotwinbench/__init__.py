"""BioTwinBench: Multi-scale whole-human computational biology & aging benchmark suite."""

__version__ = "0.12.16"

from .grader import grade_submission, grade_task
from .loader import discover_suites, load_registry, load_suite
from .schema import (
    ALLOWED_CLAIM_SCOPES,
    ALLOWED_LAYERS,
    ALLOWED_TASK_TYPES,
    GradeResult,
    SuiteGradeReport,
    validate_registry_dict,
    validate_suite_dict,
)

__all__ = [
    "ALLOWED_CLAIM_SCOPES",
    "ALLOWED_LAYERS",
    "ALLOWED_TASK_TYPES",
    "GradeResult",
    "SuiteGradeReport",
    "__version__",
    "discover_suites",
    "grade_submission",
    "grade_task",
    "load_registry",
    "load_suite",
    "validate_registry_dict",
    "validate_suite_dict",
]
