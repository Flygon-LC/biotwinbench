"""Order features. Learn at the junction and test on other samples and chromosomes."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_chromatin as m

from .evaluate import OUTCOMES, size, summary

PLAN = "34f85696492b3b5b11c8a99c54abb168bc83f8edb8fd8d11fbbe4fc36b3b7694"
BASE = [5, 6, 7]
DI = list(range(16, 32))
PATTERNS = list(range(32, 43))
MODELS = {
    "letters": BASE,
    "pairs": BASE + DI,
    "patterns": BASE + PATTERNS,
    "all": BASE + DI + PATTERNS,
    "displaced": BASE + list(range(43, 54)),
}
COMPARISONS = [("patterns", k) for k in ("zero", "letters", "pairs", "displaced")] + [
    ("all", "pairs"),
    ("letters", "zero"),
    ("pairs", "letters"),
]


def train(panel, targets, models=MODELS):
    block, count, _, _ = m.moments(panel)
    ids = np.unique(panel.sample)
    chrom = np.unique(panel.chromosome)

    def pooled(j):
        valid = chrom != j
        n = count[:, valid].sum(axis=1)
        z = block[:, valid].sum(axis=1) / np.maximum(n, 1)[:, None, None]
        return n, z

    def weights(i, stats):
        n, z = stats
        use = z[(n > 0) & (ids != i)]
        return {name: m.fit(use, cols) for name, cols in models.items()}

    fits = {}
    keys = {(i, j) for p in targets for i, j in zip(p.sample, p.chromosome)}
    for j in sorted({c for _, c in keys}):
        stats = pooled(j)
        for i, c in keys:
            if c == j:
                fits[i, c] = weights(i, stats)
    return fits, weights(-1, pooled(-1))


def score(panel, models, external=False):
    predictions = {"zero": np.zeros(len(panel.y))}
    for name, cols in MODELS.items():
        if external:
            predictions[name] = panel.x[:, cols] @ models[name]
        else:
            coefficients = np.array(
                [models[i, j][name] for i, j in zip(panel.sample, panel.chromosome)]
            )
            predictions[name] = (panel.x[:, cols] * coefficients).sum(1)
    return dict(**size(panel), **summary(panel, predictions, COMPARISONS, external))


def run(series):
    if sha256(Path(__file__).with_name("DISTANCE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Distance plan changed")
    result = {"plan": PLAN}
    for j, key in enumerate(OUTCOMES):
        panels = [m.pairs(data, target=j) for data, _, _ in series]
        fits, globalfit = train(panels[0], panels)
        result[key] = [score(p, fits) for p in panels]
    result["reference"] = []
    for _, hg, ext in series:
        eligible = [
            k
            for k in hg
            if k[2] == 1
            and all(
                len(a.get((*k[:2], hap), ())) >= 3
                for a in (hg, ext[0])
                for hap in (1, 2)
            )
        ]
        if len(eligible) < 3 or len({k[0] for k in eligible}) < 2:
            result["reference"].append(
                {"ends": len(eligible), "status": "insufficient coverage"}
            )
        else:
            result["reference"].append(
                score(m.pairs([(hg, ext[0])], 3, external=True), globalfit, True)
            )
    return result
