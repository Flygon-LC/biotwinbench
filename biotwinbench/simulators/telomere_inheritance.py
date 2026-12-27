"""Relative length across a known lineage of chromosome ends.

This state is a blood-derived assay proxy in base pairs. It does not model
within-person erosion or assign which copy was inherited.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EndModel:
    means: dict[tuple[str, str], tuple[float, float]]
    slope: float

    @classmethod
    def fit(cls, observations):
        """Pool a within-arm, within-parental-role covariance over the study."""
        groups = defaultdict(list)
        for arm, role, parent, child in observations:
            if role not in ("mother", "father") or not all(
                isfinite(x) and x > 0 for x in (parent, child)
            ):
                raise ValueError("Invalid parental role or length")
            groups[arm, role].append((parent, child))
        numerator = denominator = 0.0
        means = {}
        for key, pairs in groups.items():
            mx, my = (sum(v) / len(v) for v in zip(*pairs))
            means[key] = (mx, my)
            numerator += sum((x - mx) * (y - my) for x, y in pairs)
            denominator += sum((x - mx) ** 2 for x, y in pairs)
        if denominator <= 0:
            raise ValueError("No within-group variation")
        return cls(means, numerator / denominator)

    def step(self, arm, role, length):
        """Forecast one generation. The prediction can feed a second step."""
        if not isfinite(length) or length <= 0:
            raise ValueError("Invalid input length")
        anchor, typical = self.means[arm, role]
        return typical + self.slope * (length - anchor)
