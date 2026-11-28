# Error journal (sprint-7)

## Ledoit–Wolf constant-correlation `rho`
- Symptom: shrinkage always clipped to 0 → sample and LW portfolios identical.
- Cause: incorrect off-diagonal `rho` estimator (standardized-return version).
- Fix: use paper / `covCor` form with `theta_ii,ij` and `r_bar * sum((1/std_i)*std_j * theta)`.
- Check: shrinkage on 252×49 industry window ≈ 0.16; LW OOS vol and turnover both lower than sample.
