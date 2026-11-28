from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np


def _as_2d_float_array(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
    if x.shape[0] < 2:
        raise ValueError("Need at least 2 samples to estimate covariance")
    return x


def center(X: np.ndarray) -> np.ndarray:
    X = _as_2d_float_array(X)
    return X - X.mean(axis=0, keepdims=True)


def sample_covariance(X: np.ndarray, *, ddof: int = 1) -> np.ndarray:
    """
    Sample covariance of columns.

    Parameters
    ----------
    X : array, shape (n_samples, n_features)
        Rows are observations.
    ddof : int
        Denominator is (n_samples - ddof). ddof=1 corresponds to the unbiased estimator.
    """
    Xc = center(X)
    n = Xc.shape[0]
    denom = n - ddof
    if denom <= 0:
        raise ValueError("ddof too large for number of samples")
    return (Xc.T @ Xc) / denom


def _corr_target_from_cov(S: np.ndarray) -> np.ndarray:
    """Constant-correlation shrinkage target (Ledoit–Wolf 2004)."""
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be a square covariance matrix")
    p = S.shape[0]
    var = np.diag(S)
    std = np.sqrt(var)
    denom = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.divide(S, denom, out=np.zeros_like(S), where=denom != 0)
    off = ~np.eye(p, dtype=bool)
    r_bar = R[off].mean() if off.any() else 0.0
    F = np.empty_like(S)
    F[:] = r_bar * denom
    np.fill_diagonal(F, var)
    return F


@dataclass(frozen=True)
class ShrinkageResult:
    cov: np.ndarray
    shrinkage: float
    target: np.ndarray


def ledoit_wolf_identity(
    X: np.ndarray,
    *,
    assume_centered: bool = False,
) -> ShrinkageResult:
    """
    Ledoit–Wolf shrinkage to a scalar identity target.

    This corresponds to sklearn.covariance.LedoitWolf: target = mu * I.
    """
    X = _as_2d_float_array(X)
    if not assume_centered:
        X = X - X.mean(axis=0, keepdims=True)
    n, p = X.shape
    emp_cov = (X.T @ X) / n  # MLE covariance (ddof=0), like sklearn

    mu = np.trace(emp_cov) / p
    target = mu * np.eye(p)

    X2 = X**2
    beta_ = (X2.T @ X2) / n - emp_cov**2
    beta = beta_.sum()

    delta = ((emp_cov - target) ** 2).sum()
    shrinkage = 0.0 if delta == 0 else min(1.0, max(0.0, beta / (n * delta)))

    shrunk = shrinkage * target + (1.0 - shrinkage) * emp_cov
    return ShrinkageResult(cov=shrunk, shrinkage=float(shrinkage), target=target)


def ledoit_wolf_constant_correlation(
    X: np.ndarray,
    *,
    assume_centered: bool = False,
) -> ShrinkageResult:
    """
    Ledoit–Wolf shrinkage to the constant-correlation target (Ledoit & Wolf, 2004).

    Target keeps individual variances but replaces all pairwise correlations by their average.
    Formulas match the authors' covCor implementation / PyPortfolioOpt.
    """
    X = _as_2d_float_array(X)
    if not assume_centered:
        X = X - X.mean(axis=0, keepdims=True)
    n, p = X.shape
    S = (X.T @ X) / n  # MLE covariance (divisor n)

    var = np.diag(S)
    std = np.sqrt(var)
    denom = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.divide(S, denom, out=np.zeros_like(S), where=denom != 0)
    off = ~np.eye(p, dtype=bool)
    r_bar = R[off].mean() if off.any() else 0.0

    F = r_bar * denom
    np.fill_diagonal(F, var)

    # pi-hat: sum of asymptotic variances of entries of sqrt(n) S
    X2 = X**2
    pi_mat = (X2.T @ X2) / n - S**2
    pi_hat = float(pi_mat.sum())

    # rho-hat: AsyCov between S and F
    # diagonal part: target copies variances, so rho_ii = pi_ii
    rho_diag = float(np.trace(pi_mat))

    # off-diagonal: theta_ii,ij = E[(x_i^2 - s_ii)(x_i x_j - s_ij)]
    term1 = (X**3).T @ X / n
    term2 = np.outer(var, np.ones(p)) * S
    theta_mat = term1 - term2
    np.fill_diagonal(theta_mat, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(1.0, std, out=np.zeros_like(std), where=std != 0)
        ratio = np.outer(ratio, std)
    rho_off = float(r_bar * (ratio * theta_mat).sum())
    rho_hat = rho_diag + rho_off

    gamma_hat = float(((F - S) ** 2).sum())
    kappa = 0.0 if gamma_hat == 0 else (pi_hat - rho_hat) / gamma_hat
    shrinkage = min(1.0, max(0.0, kappa / n))

    shrunk = shrinkage * F + (1.0 - shrinkage) * S
    return ShrinkageResult(cov=shrunk, shrinkage=float(shrinkage), target=F)


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """
    Minimum-variance portfolio weights: w = Σ^{-1} 1 / (1^T Σ^{-1} 1).
    """
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    p = cov.shape[0]
    ones = np.ones(p)
    inv = np.linalg.pinv(cov)
    w = inv @ ones
    denom = ones @ w
    if denom == 0:
        raise ValueError("Degenerate covariance matrix: cannot form MV weights")
    return w / denom


def tangency_weights(mu: np.ndarray, cov: np.ndarray, *, rf: float = 0.0) -> np.ndarray:
    """
    Tangency (maximum Sharpe) portfolio weights (fully invested):
    w ∝ Σ^{-1} (μ - r_f 1), normalized so sum(w)=1.
    """
    mu = np.asarray(mu, dtype=float).reshape(-1)
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    if mu.shape[0] != cov.shape[0]:
        raise ValueError("mu length must match covariance dimension")
    p = cov.shape[0]
    ones = np.ones(p)
    excess = mu - rf * ones
    inv = np.linalg.pinv(cov)
    w = inv @ excess
    denom = ones @ w
    if denom == 0:
        raise ValueError("Degenerate case: cannot normalize tangency weights")
    return w / denom

