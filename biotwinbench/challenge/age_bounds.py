"""Identification bounds for a synthetic allocation of published parental-age associations."""

from math import fsum
from random import Random

from . import Case
from .data import CHROMOSOMES


def _endpoint(cost, lower, upper, dual):
    # Start with the minimum admissible allocations and route residual mass.
    free = 1 - fsum(lower)
    widths = [hi-lo for lo, hi in zip(lower, upper)]
    fixed = fsum(c*x for c, x in zip(cost, lower))
    if dual:
        # The concave dual attains its maximum at one of the cost knots.
        return fixed + max(
            price*free - fsum(w*max(price-c, 0) for c, w in zip(cost, widths))
            for price in cost
        )
    for c, width in sorted(zip(cost, widths)):
        add = min(free, width)
        fixed += c*add
        free -= add
    if abs(free) > 1e-10:
        raise ValueError("Infeasible chromosome envelope")
    return fixed


def _scores(panel, dual=False, fixed=False):
    rows = panel["chromosomes"]

    def shares(j):
        total = fsum(r[j] for r in rows)
        return [r[j]/total for r in rows]

    length, male, female = map(shares, (1, 2, 3))
    c = [(a-b)/l for a, b, l in zip(male, female, length)]
    out = {}
    for name, span in [("father", male), ("mother", female)]:
        eps = 0 if fixed else panel["slack"]
        lower = [(1-eps)*min(a,b) for a,b in zip(length, span)]
        upper = [(1+eps)*max(a,b) for a,b in zip(length, span)]
        costs = [_endpoint(c, lower, upper, dual), -_endpoint([-v for v in c], lower, upper, dual)]
        slopes = panel[name]
        out[name+"_min"] = min(x*s for x in costs for s in slopes)
        out[name+"_max"] = max(x*s for x in costs for s in slopes)
        out[name+"_map"] = slopes[1]*fsum(x*y for x,y in zip(c, span))
    out["contrast_min"] = out["father_min"] - out["mother_max"]
    out["contrast_max"] = out["father_max"] - out["mother_min"]
    return out


def age_case(seed):
    rng = Random(f"{seed}:age_bounds")
    rows = [row[:4] for row in CHROMOSOMES]
    rng.shuffle(rows)
    panel = {"chromosomes": rows, "slack": rng.randint(40, 340)/1000,
             "father": [1.45, 1.51, 1.57], "mother": [0.32, 0.37, 0.43]}
    sources = [
        "Jónsson et al. Nature (2017), abstract, https://doi.org/10.1038/nature24018",
        "T2T Consortium GCF_009914755.1, https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_009914755.1/",
        "Autosome lengths and map spans joined by chromosome. Cleaned chr9 male punctuation.",
        "© Bleazard et al. (2013), Fine-scale mapping of meiotic recombination in Asians, Table 2, "
        "https://doi.org/10.1186/1471-2156-14-19, https://creativecommons.org/licenses/by/2.0/",
    ]
    panel["attribution"] = sources
    values = _scores(panel)
    return Case(
        "ont_real4", "L6_physics_epistemic_guardrails",
        "Audit partial identification. Each row gives autosome, T2T length in bp, male and "
        "female map lengths in cM. Normalize each column separately over the 22 autosomes "
        "to shares L, M, F. The age associations from Jónsson et al. are separate source "
        "summaries [low, point, high] in de novo mutations per year of parental age. Treat "
        "their marginal intervals as a rectangular sensitivity range. This is a hypothetical "
        "allocation model, neither a joint confidence region nor measured chromosome rates. "
        "For each parent distribute a unit budget across all rows. Each share lies between "
        "(1-slack) times min(L,S) and (1+slack) times max(L,S), where S is M for father, "
        "F for mother. Score a parent by their age slope times the allocation-weighted "
        "mean of (M-F)/L. Give tight min and max scores varying both slope and allocation, "
        "the map-only score using the point slope and allocation S (suffix map), and tight "
        "bounds on the father minus mother contrast allowing independent choices. Explain "
        "why the actual chromosome allocation cannot be recovered from these summaries.",
        panel, values, dict.fromkeys(values, 1e-7), _scores(panel, dual=True), _scores(panel, fixed=True),
        sources=sources, scope="mathematical-model-property",
    )
