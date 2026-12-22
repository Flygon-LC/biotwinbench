"""Offline population comparison for the synthetic adult survival curve.

Sources: National Center for Health Statistics, United States Life Tables,
Table 1 for 2019 (training) and 2023 (comparison). See spec/adult_validation.md for
extraction, interpretation and limitations. No parameters are fitted here.
"""

from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

TRAINING_SOURCE = (
    "NCHS United States Life Tables, 2019, Table 1 (total U.S. population), "
    "https://www.cdc.gov/nchs/data/nvsr/nvsr70/nvsr70-19.pdf#page=10"
)

# The earlier table starts at birth. The simulation only draws on this vintage.
_TRAINING_SURVIVORS = (
    100000, 99443, 99405, 99382, 99364, 99349, 99336, 99323, 99312, 99302,
    99292, 99282, 99272, 99259, 99241, 99217, 99184, 99145, 99097, 99040,
    98975, 98901, 98818, 98728, 98631, 98531, 98427, 98319, 98207, 98090,
    97967, 97839, 97705, 97565, 97418, 97266, 97107, 96941, 96768, 96589,
    96404, 96213, 96012, 95800, 95576, 95336, 95081, 94808, 94514, 94199,
    93859, 93493, 93097, 92665, 92191, 91674, 91112, 90508, 89860, 89163,
    88415, 87611, 86751, 85839, 84877, 83868, 82810, 81692, 80510, 79256,
    77924, 76511, 75005, 73415, 71688, 69854, 67878, 65774, 63506, 61088,
    58513, 55787, 52909, 49854, 46636, 43295, 39809, 36236, 32595, 28936,
    25317, 21797, 18438, 15299, 12430, 9873, 7652, 5777, 4242, 3024,
    2090,
)

# Published 2023 l_x at ages 20 through 100, in ascending order. These are
# rounded life-table survivors out of a hypothetical 100,000 births.
_SURVIVORS = (
    98901, 98821, 98732, 98636, 98534, 98428, 98317, 98201, 98079, 97949,
    97810, 97661, 97504, 97339, 97167, 96989, 96804, 96612, 96412, 96202,
    95981, 95748, 95503, 95247, 94982, 94708, 94423, 94124, 93809, 93472,
    93113, 92729, 92319, 91881, 91409, 90901, 90354, 89764, 89126, 88434,
    87684, 86877, 86015, 85098, 84128, 83102, 82017, 80861, 79642, 78356,
    76999, 75577, 74072, 72476, 70775, 68957, 67011, 64964, 62721, 60360,
    57812, 55121, 52238, 49190, 46010, 42699, 39297, 35777, 32181, 28561,
    24974, 21481, 18146, 15028, 12181, 9645, 7447, 5598, 4088, 2897,
    1989,
)


def training_child_survival() -> dict[int, float]:
    """US 2019 period survival from live birth to each exact age through 20."""
    return {
        age: count / _TRAINING_SURVIVORS[0]
        for age, count in enumerate(_TRAINING_SURVIVORS[:21])
    }


def training_survival() -> dict[int, float]:
    """US 2019 period survival to each exact age 20–100 given survival to 20."""
    return {
        age: count / _TRAINING_SURVIVORS[20]
        for age, count in enumerate(_TRAINING_SURVIVORS[20:], start=20)
    }


def validation_report(trajectory: Sequence[Mapping[str, Any]] | None = None) -> dict:
    """Compare annual survival conditional on age 20 with the 2023 US period table.

    Supply an adult engine trajectory starting at age 20 and reaching 100.
    Ages above 100 lie outside the comparison. The shared anchor at age 20
    contributes no observation to the error metrics.
    """
    if trajectory is None:
        from .human_body_engine import run_human_body_experiment

        trajectory = run_human_body_experiment("wildtype_human_aging")["trajectory"]
    if not isinstance(trajectory, Sequence) or len(trajectory) < len(_SURVIVORS):
        raise ValueError("Expected annual survival from ages 20 through 100")

    comparisons = []
    previous = 1.0
    for i, survivors in enumerate(_SURVIVORS):
        age = 20 + i
        row = trajectory[i]
        if not isinstance(row, Mapping) or type(row.get("age")) is not int or row["age"] != age:
            raise ValueError(f"Expected an annual record at age {age}")
        survival = row.get("survival")
        if type(survival) not in (float, int) or not 0 <= survival <= previous:
            raise ValueError(f"Expected nonincreasing survival in [0, 1] at age {age}")
        if age == 20:
            if survival != 1:
                raise ValueError("Survival must equal 1 at age 20")
            continue
        previous = survival
        reference = survivors / _SURVIVORS[0]
        comparisons.append({
            "age": age,
            "observed_survival": reference,
            "model_survival": survival,
            "signed_error": survival - reference,
        })

    errors = [row["signed_error"] for row in comparisons]
    worst = max(comparisons, key=lambda row: abs(row["signed_error"]))
    return {
        "source": {
            "population": "United States, total population",
            "period_year": 2023,
            "table": "NCHS United States Life Tables, 2023, Table 1",
            "url": "https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-06.pdf#page=14",
            "survivors_at_age_20": _SURVIVORS[0],
        },
        "scope": "Population comparison only. This cannot validate individual predictions.",
        "conditional_on_age": 20,
        "mean_absolute_error": fmean(map(abs, errors)),
        "mean_signed_error": fmean(errors),
        "max_absolute_error": abs(worst["signed_error"]),
        "age_at_max_absolute_error": worst["age"],
        "comparisons": comparisons,
    }
