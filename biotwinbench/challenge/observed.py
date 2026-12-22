"""Grouped, out-of-fold statistics on open human data. See spec/observed.md."""

from copy import deepcopy
from math import dist, exp, fsum, sqrt
from random import Random
from statistics import correlation, fmean, linear_regression, pvariance

from . import Case
from .controls import _fit
from .data import CHROMOSOMES, EMBRYOS, GENES, TISSUES, XCI_BLOCKS


def _folds(rng, groups, k):
    # A whole embryo, chromosome or preaggregated donor block moves as one unit.
    rows = deepcopy(groups)
    rng.shuffle(rows)
    return [rows[i::k] for i in range(k)]


def _splits(folds):
    for i, test in enumerate(folds):
        yield [row for j, fold in enumerate(folds) if i != j for row in fold], test


def _rms(errors):
    return sqrt(fmean(e * e for e in errors))


def _day_kernel(train, k):
    """Select genes and evaluate distances in train-standardized coordinates."""
    y = [day for day, *_ in train for _ in range(2)]
    x = [pool for _, a, b in train for pool in (a, b)]
    cols = list(zip(*x, strict=True))
    genes = sorted(range(len(cols)), key=lambda j: -abs(correlation(cols[j], y)))[:k]
    scales = [(j, fmean(cols[j]), sqrt(pvariance(cols[j]))) for j in genes]

    def transform(pool):
        return [(pool[j] - m) / s for j, m, s in scales]

    cloud = list(map(transform, x))

    def predict(pool):
        q = transform(pool)
        weights = [exp(-dist(row, q)**2 / 2) for row in cloud]
        return fsum(w * v for w, v in zip(weights, y)) / fsum(weights)

    return predict


def _day_direct(train, k):
    """Recompute with unscaled cross-products and inverse-variance weighting."""
    rows = [(day, pool) for day, *pair in train for pool in pair]
    n = len(rows)
    sy = sum(day for day, _ in rows)
    stats = []
    for j in range(len(rows[0][1])):
        sx = fsum(x[j] for _, x in rows)
        var = fsum(x[j]**2 for _, x in rows) / n - (sx / n)**2
        cov = fsum(day * x[j] for day, x in rows) / n - sx * sy / n**2
        # The missing target variance is common to every squared correlation.
        stats.append((-cov**2 / var, j, 0.5 / var))
    selected = sorted(stats)[:k]

    def predict(pool):
        numerator = denominator = 0.
        for day, x in rows:
            weight = exp(-sum(c * (pool[j] - x[j])**2 for _, j, c in selected))
            numerator += day * weight
            denominator += weight
        return numerator / denominator

    return predict


def _day_scores(folds, k, model):
    errors, gaps, by_day = [], [], {day: [] for day in range(3, 8)}
    for train, test in _splits(folds):
        predict = model(train, k)
        for day, a, b in test:
            first, second = predict(a), predict(b)
            error = (first + second) / 2 - day
            errors.append(error)
            gaps.append(first - second)
            by_day[day].append(abs(error))
    return dict(rmse=_rms(errors), bias=fmean(errors), pool_rms=_rms(gaps),
                macro_mae=fmean(map(fmean, by_day.values())),
                late_minus_early=fmean(by_day[7]) - fmean(by_day[3]))


def _expression(rng):
    folds = _folds(rng, EMBRYOS, 5)
    k = rng.randint(6, 10)

    def constant(train, _):
        mean = fmean(day for day, *_ in train)
        return lambda pool: mean

    values = _day_scores(folds, k, _day_kernel)
    return Case(
        "ont_real1", "L3_cellular_fate_ecm",
        "Reproduce embryo-disjoint validation on Petropoulos et al. Each row is [day, pool A, pool B], "
        "two disjoint cell pools from one embryo in log(1 + pseudobulk counts per million), in genes order. "
        "Hold out each fold once. Use only other folds to train, treating each pool as a row with its embryo's day. "
        "Rank genes by descending absolute Pearson correlation with day, ties by earlier column. Use the top k. "
        "Z-score each selected gene using training pools and population SD. For each held-out pool predict day "
        "by the weighted mean of all training pool days with weights exp(-squared Euclidean distance/2) "
        "in those coordinates. Average both predictions for each held-out embryo. Use held-out days only to "
        "score. Pool all out-of-fold errors (prediction minus day) across embryos. Return rmse and bias "
        "(mean signed error), pool_rms (root mean squared difference between the two pool predictions), "
        "macro_mae (equal mean of the five day-specific MAEs) and late_minus_early (day 7 MAE minus day 3 MAE). "
        "These are retrospective developmental-stage statistics only.",
        {"genes": GENES.copy(), "k": k, "folds": folds}, values, dict.fromkeys(values, 1e-6),
        _day_scores(folds, k, _day_direct), _day_scores(folds, k, constant),
        sources=["Petropoulos et al. Cell (2016), https://doi.org/10.1016/j.cell.2016.03.023",
                 "Pooled and transformed from https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3929",
                 "https://www.ebi.ac.uk/about/terms-of-use/"],
    )


def _map_predictions(train, test, outcome, verify):
    # Two nested models. Residualize the map contrast against length in the
    # forward computation and solve both full systems directly for verification.
    x = [row[1] / 1e6 for row in train]
    z = [row[3] - row[2] for row in train]
    y = [row[outcome + 1] - row[outcome] for row in train]
    if verify:
        reduced = [[v] for v in x]
        full = [[v, w] for v, w in zip(x, z)]
        for row in test:
            q = [row[1] / 1e6, row[3] - row[2]]
            yield _fit(reduced, y, q[:1], 0), _fit(full, y, q, 0)
    else:
        a, b = linear_regression(x, y)
        c, d = linear_regression(x, z)
        rz = [w - c * v - d for v, w in zip(x, z)]
        slope = fsum(u * t for u, t in zip(rz, y)) / fsum(u**2 for u in rz)
        for row in test:
            length = row[1] / 1e6
            base = a * length + b
            yield base, base + slope * (row[3] - row[2] - c * length - d)


def _map_scores(folds, verify=False, length_only=False):
    result, errors = {}, []
    for label, outcome in (("fc", 4), ("hut", 6)):
        base, full = [], []
        for train, test in _splits(folds):
            estimates = _map_predictions(train, test, outcome, verify)
            for row, (a, b) in zip(test, estimates, strict=True):
                truth = row[outcome + 1] - row[outcome]
                base.append(a - truth)
                full.append((a if length_only else b) - truth)
        errors.append(full)
        result[label + "_rmse"] = _rms(full)
        result[label + "_skill"] = 1 - (_rms(full) / _rms(base))**2
    result["contrast_rmse"] = _rms(a - b for a, b in zip(*errors, strict=True))
    return result


def _recombination(rng):
    folds = _folds(rng, CHROMOSOMES, 5)
    values = _map_scores(folds)
    return Case(
        "ont_real2", "L0_molecular_machinery",
        "Test whether the sex-specific map contrast adds predictive value beyond T2T autosome length for "
        "published maternal age associations. Lengths, map spans and age contrasts come from separate sources "
        "joined only by chromosome. FC and HUT denote French-Canadian and Hutterite cohorts. Age columns are "
        "mean maternal crossover counts per transmission. For each cohort separately let y = mean at age >=30 "
        "minus mean at age <30. Hold each chromosome fold out once for both cohorts. On all other chromosomes "
        "fit two unweighted ordinary least squares regressions with intercepts. The reduced predictors are "
        "length in Mb alone. The full predictors are length in Mb and female cM minus male cM. Predict the held-out "
        "chromosomes with each fit, using held-out outcomes only to score. Across all 22 chromosomes, give each "
        "cohort's full-model RMSE (fc_rmse, hut_rmse) and skill = 1 - full SSE / reduced SSE (fc_skill, hut_skill). "
        "Also return contrast_rmse, the RMSE of the full model for FC minus HUT, differencing predictions and "
        "outcomes within each chromosome. Interpret only as cross-cohort associations, without causal claims.",
        {"columns": ["chr", "T2T_bp", "male_cM", "female_cM", "FC_lt30", "FC_ge30", "HUT_lt30", "HUT_ge30"],
         "folds": folds}, values, dict.fromkeys(values, 1e-7),
        _map_scores(folds, verify=True), _map_scores(folds, length_only=True),
        sources=["T2T Consortium GCF_009914755.1, https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_009914755.1/",
                 "Autosome-only join. Corrected trailing punctuation in chr9 male map.",
                 "© Bleazard et al. (2013), Fine-scale mapping of meiotic recombination in Asians, Table 2, "
                 "https://doi.org/10.1186/1471-2156-14-19, https://creativecommons.org/licenses/by/2.0/",
                 "© Hussin et al. (2011), Age-Dependent Recombination Rates in Human Pedigrees, Table S4, "
                 "https://doi.org/10.1371/journal.pgen.1002251.s008, https://creativecommons.org/licenses/by/4.0/"],
    )


def _moments(blocks):
    # Sum independent blocks before centering. Do not lose between-block variation.
    return [tuple(map(sum, zip(*rows, strict=True))) for rows in zip(*blocks, strict=True)]


def _center(row, verify):
    n, x, y, xx, xy, yy = row
    m, v = x / (1e6 * n), y / (1e6 * n)
    if verify:
        return (m, v, xx / 1e12 - n * m**2, xy / 1e12 - n * m * v, yy / 1e12 - n * v**2)
    return (m, v, (n * xx - x*x) / (n * 1e12), (n * xy - x*y) / (n * 1e12),
            (n * yy - y*y) / (n * 1e12))


def _tissue_fit(train, penalty, verify=False, means_only=False):
    centered = [_center(row, verify) for row in _moments(train)]
    common = fsum(t[3] for t in centered) / fsum(t[2] for t in centered)
    for mx, my, xx, xy, _ in centered:
        if means_only:
            slope = 0.
        elif verify:
            slope = common + (xy - common * xx) / (xx + penalty)
        else:
            slope = (xy + penalty * common) / (xx + penalty)
        yield my - slope * mx, slope, my


def _sse(row, a, b, verify):
    n, x, y, xx, xy, yy = row
    if verify:
        # Expand the squared residual without any held-out centering.
        return n*a*a + 2*a*(b*x - y)/1e6 + (b*b*xx - 2*b*xy + yy)/1e12
    mx, my, cxx, cxy, cyy = _center(row, False)
    return cyy - 2*b*cxy + b*b*cxx + n*(my - a - b*mx)**2


def _xci_scores(folds, penalty, verify=False, means_only=False):
    errors, counts = [0.] * len(TISSUES), [0] * len(TISSUES)
    reference, slopes = [], []
    for train, test in _splits(folds):
        fits = _tissue_fit(train, penalty, verify, means_only)
        for t, (row, (a, b, mean)) in enumerate(zip(_moments(test), fits, strict=True)):
            errors[t] += _sse(row, a, b, verify)
            counts[t] += row[0]
            reference.append(_sse(row, mean, 0., verify))
            slopes.append(b)
    return dict(pooled_rmse=sqrt(fsum(errors) / sum(counts)), skill=1 - fsum(errors) / fsum(reference),
                macro_rmse=fmean(sqrt(e / n) for e, n in zip(errors, counts)),
                mean_slope=fmean(slopes), slope_sd=sqrt(pvariance(slopes)))


def _xci(rng):
    folds = _folds(rng, XCI_BLOCKS, 4)
    penalty = rng.randint(5, 25) / 100
    values = _xci_scores(folds, penalty)
    return Case(
        "ont_real3", "L1_regulatory_epigenome",
        "Audit donor-disjoint GTEx X-inactivation skew associations using Werner et al. Each of four folds "
        "contains two disjoint donor blocks. Each block lists one row per tissue in tissues order. Each row "
        "summarizes matched donors with whole blood skew x and tissue skew y. The listed sums use X = 1e6*x, "
        "Y = 1e6*y. Use original fraction units in all calculations. A donor can contribute to several tissues "
        "within one block. Hold out both blocks in each fold together. Pool the six training blocks by tissue "
        "before computing means and unnormalized centered sums Cxx and Cxy. Fit a common within-tissue slope "
        "B = sum(Cxy)/sum(Cxx) across tissues. For each tissue fit b = (Cxy + penalty*B)/(Cxx + penalty) "
        "and intercept mean(y) - b*mean(x) from training only. Score linear predictions on the held-out pairs "
        "via their moments, without clipping. Return pooled_rmse across all out-of-fold pairs, macro_rmse "
        "(equal mean of tissue RMSEs after pooling folds), skill (1 - pooled SSE divided by pooled SSE of "
        "training tissue means), mean_slope and slope_sd (unweighted mean and population SD of the 32 fitted b's). "
        "These are associations of folded XCI skew estimates, without parental direction or gene-level escape calls.",
        {"tissues": TISSUES.copy(), "columns": ["n", "sum_X", "sum_Y", "sum_XX", "sum_XY", "sum_YY"],
         "penalty": penalty, "folds": folds}, values, dict.fromkeys(values, 1e-7),
        _xci_scores(folds, penalty, verify=True), _xci_scores(folds, penalty, means_only=True),
        sources=["Werner, Hover & Gillis (2024), https://doi.org/10.1038/s41467-024-53449-1",
                 "Pooled GTEx statistics from JonathanMWerner, John Hover & John Lee, "
                 "gillislab/cross_mammal_xci v1.0, https://doi.org/10.5281/zenodo.13774727, "
                 "https://creativecommons.org/licenses/by/4.0/"],
    )


def cases(seed: int) -> list[Case]:
    """Each target summarizes multiple held-out folds, with no single regression query."""
    rng = Random(seed)
    result = [_expression(rng), _recombination(rng), _xci(rng)]
    for case in result:
        # Attribution must travel with extracts even in standalone blind exports.
        case.observations["attribution"] = case.sources.copy()
        case.scope = "human-observational-cohort"
    return result
