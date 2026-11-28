# Interview journal — sprint-7

## Topics to rehearse
- Why sample covariance breaks for MV portfolios when `p` is large: estimation error → extreme weights → high turnover and OOS vol.
- Ledoit–Wolf idea in one sentence: shrink noisy Σ toward a structured target; optimal intensity from asymptotic risk.
- Constant-correlation target vs sklearn identity target — when each is appropriate.
- Derive `w_MV = Σ⁻¹1 / (1ᵀ Σ⁻¹1)` from the Lagrangian without looking.
- How to test whether a signal is “just” factor exposure: regress on FF3+Mom, look at alpha and R².
- PCA of returns: first PC ≈ market; industry panels have larger PC1 share than single-name panels.

## Open questions / follow-ups
- Compare LW const-corr vs identity target in the same rolling MV backtest.
- Asset-level panel (not industries) for a closer match to the “25–40% PC1” rule of thumb.
