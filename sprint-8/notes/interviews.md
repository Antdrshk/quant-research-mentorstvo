# Interview journal — sprint-8

## Topics to rehearse
- Difference between **time-series** and **cross-sectional** operators in alpha formulas.
- Why leakage often hides in indexing (`t` signal vs `t+1` return), rolling windows, and accidental forward fills.
- Why realistic daily IC in equities is small: `~0.01–0.03` is already meaningful.
- What neutralization does:
  - remove broad market-level drift,
  - remove exposure to rolling beta,
  - reveal whether signal survives as stock-selection alpha.
- Why Sharpe and IC do not map one-to-one:
  - breadth,
  - transfer coefficient,
  - turnover / implementation frictions,
  - quintile spread is not the same as the optimal Grinold portfolio.

## Quick answers
- **IC**: cross-sectional rank correlation between today’s signal and future return.
- **ICIR**: stability of IC over time, `mean(IC) / std(IC)`.
- **Rank turnover**: how much the ranking of names changes from one day to the next.
- **Fundamental law**: `IR ≈ IC * sqrt(BR)` (optionally with transfer coefficient if implementation is imperfect).

## Good follow-ups
- Add sector neutralization next to beta neutralization.
- Compare raw close-based alphas with alphas built on adjusted close or dollar volume.
- Scale up the universe to a broader equity panel to reduce sparse-rank pathologies.
