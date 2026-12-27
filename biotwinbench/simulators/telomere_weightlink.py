"""Nested forecasts of follow-up weight or ΔCt from baseline measurements."""

from dataclasses import dataclass

import numpy as np

PENALTIES = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
MODELS = ("repeat", "linear", "linked", "quadratic", "quadratic_linked")


def stratify(group, cluster, k, rng):
    """Shuffle whole assay clusters, distributing each group over k folds."""
    labels, first, index = np.unique(cluster, return_index=True, return_inverse=True)
    index = index.ravel()
    if k < 2 or not np.array_equal(group[first][index], group):
        raise ValueError("Need disjoint clusters nested inside groups")
    folds = np.empty(len(labels), dtype=int)
    for g in np.unique(group):
        units = rng.permutation(np.flatnonzero(group[first] == g))
        if len(units) < k:
            raise ValueError("Too few clusters per group")
        folds[units] = np.arange(len(units)) % k
    return folds[index]


def _scale(x, train):
    sd = x[train].std(axis=0)
    return (x - x[train].mean(axis=0)) / np.where(sd > 1e-10, sd, 1)


@dataclass(frozen=True)
class Task:
    # Continuous columns are the starting measurement, age, duration and
    # the optional second measurement. Do not include any follow-up feature.
    continuous: np.ndarray
    sex: np.ndarray
    group: np.ndarray
    cluster: np.ndarray
    y: np.ndarray

    @classmethod
    def make(cls, data, target):
        if target == "weight":
            start, extra, end = "weight0", "T", "weight1"
        elif target == "assay":
            start, extra, end = "T", "weight0", "U"
        else:
            raise ValueError("Expected weight or assay")
        x = np.column_stack([data[k] for k in (start, "age", "duration", extra)])
        vectors = [np.asarray(data[k]) for k in ("sex", "group", "cluster", end)]
        if (
            x.shape != (len(x), 4)
            or not np.isfinite(x).all()
            or any(v.shape != (len(x),) or not np.isfinite(v).all() for v in vectors)
        ):
            raise ValueError("Need finite aligned measurements")
        return cls(x, *vectors)

    def design(self, train, linked, quadratic):
        """Represent a new group by the average of the training indicators."""
        n = 4 if linked else 3
        groups = np.unique(self.group[train])
        indicators = (self.group[:, None] == groups).astype(float)
        indicators[~indicators.any(axis=1)] = indicators[train].mean(axis=0)
        x = _scale(
            np.column_stack((self.continuous[:, :n], self.sex, indicators)), train
        )
        if not quadratic:
            return x
        # Squares for continuous terms, all cross-products except group × group.
        i, j = np.triu_indices(x.shape[1])
        keep = (i < n) | ((i == n) & (j > n))
        products = x[:, i[keep]] * x[:, j[keep]]
        return np.column_stack((x, _scale(products, train)))

    def grid(self, train, test, linked, quadratic):
        """Predict levels for every penalty, fitting either a level or a change."""
        x = self.design(train, linked, quadratic)
        start = self.continuous[:, 0]
        y = self.y[train]
        responses = np.column_stack((y, y - start[train]))
        intercept = responses.mean(axis=0)
        u, s, vt = np.linalg.svd(x[train], full_matrices=False)
        shrink = s[:, None] / (s[:, None] ** 2 + len(train) * PENALTIES)
        estimates = np.einsum(
            "ij,jp,ja->iap", x[test] @ vt.T, shrink, u.T @ (responses - intercept)
        )
        estimates += intercept[None, :, None]
        estimates[:, 1, :] += start[test, None]
        return estimates.reshape(len(test), -1)

    def predict(self, train, test, rng):
        """Tune each regression independently on common inner folds, then refit."""
        if np.intersect1d(self.cluster[train], self.cluster[test]).size:
            raise ValueError("Assay cluster shared across train and test")
        inner = stratify(self.group[train], self.cluster[train], 4, rng)
        out = [self.continuous[test, 0]]
        for quadratic in (False, True):
            for linked in (False, True):
                error = np.zeros(2 * len(PENALTIES))
                for fold in range(4):
                    fit, valid = train[inner != fold], train[inner == fold]
                    grid = self.grid(fit, valid, linked, quadratic)
                    error += ((grid - self.y[valid, None]) ** 2).sum(axis=0)
                out.append(self.grid(train, test, linked, quadratic)[:, error.argmin()])
        return np.column_stack(out)

    def errors(self, holdout=False, seed=6731):
        """One out-of-fold error per row and model for every partition."""
        rng = np.random.default_rng(seed)
        result = np.empty((1 if holdout else 10, len(self.y), len(MODELS)))
        for rep in result:
            folds = (
                self.group if holdout else stratify(self.group, self.cluster, 5, rng)
            )
            for fold in np.unique(folds):
                train = np.flatnonzero(folds != fold)
                test = np.flatnonzero(folds == fold)
                rep[test] = self.predict(train, test, rng) - self.y[test, None]
        return result
