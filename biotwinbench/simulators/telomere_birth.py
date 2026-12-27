"""A two-tissue prediction of a standardized later T/S reading.

Use only standardized birth measures and their correlation. The prediction is a
relative score. Age-four outcomes must never enter the function or its scaling.
"""

from math import isfinite

from .tissue_telomeres import conditional_weight


def birth_score(cord, placenta, birth_r, rho, persistence=1.0):
    """Keep cord history and borrow only the linear residual from placenta."""
    if (
        not all(map(isfinite, (cord, placenta, birth_r, rho, persistence)))
        or abs(birth_r) >= 1
        or not 0 <= persistence <= 1
    ):
        raise ValueError("Invalid measurements or slopes")
    return persistence * cord + conditional_weight(rho, 1) * (placenta - birth_r * cord)
