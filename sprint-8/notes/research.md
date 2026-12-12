# Research notes — sprint-8

## Alpha design
- Chosen WorldQuant formulas: `#2, #3, #4, #6, #12, #13, #14, #15, #16, #17`.
- Core distinction:
  - **cross-sectional operators** (`rank`) compare assets on the same date;
  - **time-series operators** (`delay`, `delta`, `ts_rank`, `ts_corr`, `decay_linear`) only use past values for each asset.
- On free daily OHLCV data there is no true trade-value VWAP everywhere, so the sprint uses a daily proxy `vwap ≈ (open + high + low + close) / 4`.

## Evaluation
- Daily IC is the cross-sectional **Spearman** correlation between signal at date `t` and return from `t` to `t+1`.
- ICIR is `mean(IC) / std(IC)` on the daily IC series.
- Rank turnover is the average day-to-day change in cross-sectional percentile ranks.
- Neutralization is done by cross-sectional OLS residualization on:
  - intercept (demeaning / market-level component),
  - rolling market beta estimated from the last 252 daily returns.

## Practical observations
- A small, narrow universe can make some alphas degenerate:
  - very few valid IC observations,
  - repeated ranks,
  - unstable rolling correlations.
- On the tech-heavy panel used here, `alpha017` stays usable after neutralization, while `alpha003` and `alpha015` become sparse / unstable.
