from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t


EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class MultipleTestingResult:
    reject: np.ndarray
    adjusted_pvalues: np.ndarray


def sharpe_tstat(returns: pd.Series | np.ndarray) -> float:
    x = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if x.size < 2:
        return np.nan
    sigma = x.std(ddof=1)
    if sigma == 0:
        return np.nan
    return float(np.sqrt(x.size) * x.mean() / sigma)


def pvalues_from_tstats(tstats: pd.Series | np.ndarray, df: int) -> np.ndarray:
    tstats = np.asarray(tstats, dtype=float)
    return 2.0 * student_t.sf(np.abs(tstats), df=df)


def bonferroni(pvalues: pd.Series | np.ndarray, alpha: float = 0.05) -> MultipleTestingResult:
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    adjusted = np.minimum(1.0, p * m)
    reject = adjusted <= alpha
    return MultipleTestingResult(reject=reject, adjusted_pvalues=adjusted)


def holm(pvalues: pd.Series | np.ndarray, alpha: float = 0.05) -> MultipleTestingResult:
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * sorted_p)
    adjusted_sorted = np.minimum(1.0, adjusted_sorted)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    reject = adjusted <= alpha
    return MultipleTestingResult(reject=reject, adjusted_pvalues=adjusted)


def benjamini_hochberg(pvalues: pd.Series | np.ndarray, alpha: float = 0.05) -> MultipleTestingResult:
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = sorted_p * m / (np.arange(1, m + 1))
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.minimum(1.0, adjusted_sorted)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    reject = adjusted <= alpha
    return MultipleTestingResult(reject=reject, adjusted_pvalues=adjusted)


def expected_max_sharpe(var_trials: float, n_trials: int) -> float:
    if n_trials < 2:
        return 0.0
    if var_trials < 0:
        raise ValueError("var_trials must be non-negative")
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_trials) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def probabilistic_sharpe_ratio(
    sr: float,
    sr_benchmark: float,
    T: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    if T < 2:
        raise ValueError("T must be at least 2")
    denom = np.sqrt(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2)
    if denom <= 0:
        return np.nan
    z = (sr - sr_benchmark) * np.sqrt(T - 1.0) / denom
    return float(norm.cdf(z))


def deflated_sharpe(
    sr: float,
    n_trials: int,
    skew: float,
    kurt: float,
    T: int,
    *,
    var_trials: float | None = None,
) -> float:
    if var_trials is None:
        var_trials = 1.0 / max(T - 1.0, 1.0)
    sr0 = expected_max_sharpe(var_trials, n_trials)
    return probabilistic_sharpe_ratio(sr, sr0, T, skew, kurt)
