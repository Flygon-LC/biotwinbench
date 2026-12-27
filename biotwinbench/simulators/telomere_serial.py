"""Symmetric sharing of standardized starting measurements across channels."""

from itertools import combinations

import numpy as np


def step_matrix(n, members, pull, *, start=None, change_cov=None):
    """Predict centered change. Optional retrospective refit of each own slope."""
    ids = tuple(members)
    if not (
        len(set(ids)) == len(ids) >= 2
        and min(ids) >= 0
        and max(ids) < n
        and np.isfinite(pull)
    ):
        raise ValueError("Invalid group or sharing weight")
    A = np.zeros((n, n))
    for i, j in combinations(ids, 2):
        A[i, j] = A[j, i] = pull / (len(ids) - 1)
    if start is None and change_cov is None:
        return A - np.diag(A.sum(axis=1))
    if start is None or change_cov is None:
        raise ValueError("Need both training summaries")
    if (
        start.shape != (n, n)
        or change_cov.shape != (n,)
        or not np.isfinite(start).all()
        or not np.isfinite(change_cov).all()
        or not np.allclose(np.diag(start), 1)
    ):
        raise ValueError("Expected baseline correlation matrix and covariance vector")
    return A + np.diag(change_cov - (A * start).sum(axis=1))


def update(baseline, coefficients):
    """Return the next visit on centered, baseline-SD scales."""
    x = np.asarray(baseline, dtype=float)
    if (
        x.ndim not in (1, 2)
        or coefficients.shape != (x.shape[-1], x.shape[-1])
        or not (np.isfinite(x).all() and np.isfinite(coefficients).all())
    ):
        raise ValueError("Incompatible or missing measurements")
    return x + x @ coefficients.T


def scales(a, b):
    """Infer later and change SDs in units of starting SD."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.all((abs(a) < 1) & (abs(b) < 1)):
        raise ValueError("Require nondegenerate correlations")
    ratio = np.sqrt((1 - b * b) / (1 - a * a))
    denom = b - a * ratio
    if np.any(denom <= 0):
        raise ValueError("Incompatible correlations")
    return 1 / denom, ratio / denom


def reconstruct(start, end, difference, base_change, base_end):
    """Return covariance of X, covariance of D, symmetric part of Cov(X,D)."""
    k, d = scales(base_change, base_end)
    n = len(k)
    for r in (start, end, difference):
        if (
            r.shape != (n, n)
            or not np.allclose(r, r.T)
            or not np.allclose(np.diag(r), 1)
            or not np.isfinite(r).all()
            or np.linalg.eigvalsh(r)[0] < -1e-10
        ):
            raise ValueError("Invalid correlation matrix")
    cov = difference * np.outer(d, d)
    return start, cov, (end * np.outer(k, k) - start - cov) / 2


def loss(moments, coefficients):
    """Average error variance is identified only for symmetric coefficients."""
    R, D, Z = moments
    A = coefficients
    if A.shape != R.shape or not np.allclose(A, A.T, rtol=0, atol=1e-12):
        raise ValueError("Direction missing for asymmetric dynamics")
    return (np.trace(D) + np.sum((A @ R) * A) - 2 * np.sum(A * Z)) / len(A)


def best_symmetric(moments):
    """Fit a symmetric matrix using outcomes. This is a descriptive floor."""
    R, _, Z = moments
    e, U = np.linalg.eigh(R)
    if e.min() <= 0:
        raise ValueError("Expected positive definite baseline")
    return U @ (2 * (U.T @ Z @ U) / (e[:, None] + e)) @ U.T


def three_tables(start, later, delta):
    """Noncentral moments on the same people with the same scales."""
    for x in (start, later, delta):
        if (
            x.ndim != 2
            or x.shape[0] != x.shape[1]
            or x.shape != start.shape
            or not np.isfinite(x).all()
            or not np.allclose(x, x.T)
        ):
            raise ValueError("Expected aligned symmetric second moments")
    return start, delta, (later - start - delta) / 2


def fit_network(moments, edges, penalty):
    """Ridge on a symmetric graph. Each undirected edge contributes two slopes."""
    R, _, Z = moments
    n = len(R)
    if (
        not np.isfinite(penalty)
        or penalty < 0
        or len(set(edges)) != len(edges)
        or any(not 0 <= i < j < n for i, j in edges)
    ):
        raise ValueError("Invalid edges or penalty")
    basis = np.zeros((n + len(edges), n, n))
    for k, (i, j) in enumerate([(i, i) for i in range(n)] + list(edges)):
        basis[k, i, j] = basis[k, j, i] = 1.0
    B = basis.reshape(len(basis), -1)
    H = (basis @ (R + penalty * np.eye(n))).reshape(B.shape) @ B.T
    coefficients = np.linalg.solve(H, B @ Z.ravel())
    return (coefficients @ B).reshape(n, n)


def outcome_loss(moments, coefficients, index, others):
    """Marginal squared error with E[X_j D_index] supplied for j != index."""
    R, D, Z = moments
    extra = np.asarray(others, dtype=float)
    n = len(R)
    if (
        not 0 <= index < n
        or coefficients.shape != (n, n)
        or extra.shape != (n - 1,)
        or not np.isfinite(extra).all()
    ):
        raise ValueError("Need one cross moment from each other input")
    c = np.insert(extra, index, Z[index, index])
    row = coefficients[index]
    return D[index, index] + row @ R @ row - 2 * row @ c
