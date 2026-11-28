# Research notes — sprint-7

## Covariance
- Sample covariance is noisy when `p` is large relative to `n` (here: 49 industries, lookback 252).
- Ledoit–Wolf to **constant correlation** keeps variances, shrinks correlations toward their average.
- Important: sklearn `LedoitWolf` shrinks to **scalar × I**, not constant correlation. Compare that variant separately (`ledoit_wolf_identity`).

## Portfolios
- Global minimum-variance: `w = Σ^{-1} 1 / (1ᵀ Σ^{-1} 1)`.
- Tangency (max Sharpe, fully invested): `w ∝ Σ^{-1}(μ − r_f 1)`, then normalize to sum 1.
- Out-of-sample: shrinkage usually cuts turnover and realized volatility vs raw sample Σ.

## Factors / PCA
- Momentum long-short spread loads heavily on the Mom factor (high `beta_Mom`, high R²).
- Short-term reversal is less well explained by FF3+Mom.
- PCA on **industry** correlation matrix has a larger first component than typical individual-stock panels (~25–40%), because industries already average away idiosyncratic noise.
