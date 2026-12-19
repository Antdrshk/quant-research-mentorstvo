from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def forward_returns(close: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    close = close.astype(float)
    return close.pct_change(horizon, fill_method=None).shift(-horizon)


def _row_spearman(x: pd.Series, y: pd.Series, min_assets: int) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < min_assets:
        return np.nan
    xr = x[valid].rank(method="average")
    yr = y[valid].rank(method="average")
    if xr.nunique() < 2 or yr.nunique() < 2:
        return np.nan
    return xr.corr(yr)


def daily_spearman_ic(
    signal: pd.DataFrame,
    forward_ret: pd.DataFrame,
    *,
    min_assets: int = 5,
) -> pd.Series:
    signal, forward_ret = signal.align(forward_ret, join="inner", axis=0)
    signal, forward_ret = signal.align(forward_ret, join="inner", axis=1)
    valid = signal.notna() & forward_ret.notna()
    n = valid.sum(axis=1)

    xr = signal.rank(axis=1, method="average")
    yr = forward_ret.rank(axis=1, method="average")

    xr = xr.where(valid)
    yr = yr.where(valid)

    x_mean = xr.sum(axis=1) / n
    y_mean = yr.sum(axis=1) / n

    x_centered = xr.sub(x_mean, axis=0)
    y_centered = yr.sub(y_mean, axis=0)

    num = (x_centered * y_centered).sum(axis=1)
    den = ((x_centered**2).sum(axis=1) * (y_centered**2).sum(axis=1)) ** 0.5

    ic = num / den
    ic = ic.where((n >= min_assets) & den.gt(0))
    return ic.rename("daily_ic")


def icir(ic: pd.Series) -> float:
    ic = ic.dropna()
    if len(ic) < 2:
        return np.nan
    sigma = ic.std(ddof=1)
    if sigma == 0:
        return np.nan
    return float(ic.mean() / sigma)


def ic_decay(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    *,
    horizons: Iterable[int] = range(1, 21),
    min_assets: int = 5,
) -> pd.Series:
    close = close.astype(float)
    out: dict[int, float] = {}
    for horizon in horizons:
        ic = daily_spearman_ic(signal, forward_returns(close, horizon), min_assets=min_assets)
        out[horizon] = float(ic.mean())
    return pd.Series(out, name="mean_ic")


def daily_rank_turnover(signal: pd.DataFrame) -> pd.Series:
    ranks = signal.rank(axis=1, method="average", pct=True)
    turnover = ranks.diff().abs().mean(axis=1) / 2.0
    return turnover.rename("rank_turnover")


def average_rank_turnover(signal: pd.DataFrame) -> float:
    turnover = daily_rank_turnover(signal).dropna()
    if turnover.empty:
        return np.nan
    return float(turnover.mean())


def signal_correlation_matrix(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    stacked = {}
    for name, signal in signals.items():
        stacked[name] = signal.stack(future_stack=True).dropna()
    return pd.DataFrame(stacked).corr()


def rolling_market_beta(close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    asset_ret = close.astype(float).pct_change(fill_method=None)
    market_ret = asset_ret.mean(axis=1)
    market_var = market_ret.rolling(window=window, min_periods=window).var()
    out = {}
    for column in asset_ret.columns:
        cov = asset_ret[column].rolling(window=window, min_periods=window).cov(market_ret)
        out[column] = cov / market_var
    return pd.DataFrame(out, index=asset_ret.index)


def neutralize_signal(signal: pd.DataFrame, beta: pd.DataFrame, *, min_assets: int = 5) -> pd.DataFrame:
    signal, beta = signal.align(beta, join="inner", axis=0)
    signal, beta = signal.align(beta, join="inner", axis=1)
    residuals = pd.DataFrame(index=signal.index, columns=signal.columns, dtype=float)
    for dt in signal.index:
        y = signal.loc[dt]
        x_beta = beta.loc[dt]
        valid = y.notna() & x_beta.notna()
        if valid.sum() < min_assets:
            continue
        X = np.column_stack([np.ones(valid.sum()), x_beta[valid].to_numpy(dtype=float)])
        yv = y[valid].to_numpy(dtype=float)
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        residuals.loc[dt, valid.index[valid]] = yv - X @ coef
    return residuals


def quintile_spread_returns(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    *,
    n_quantiles: int = 5,
    min_assets: int = 10,
) -> pd.Series:
    fwd = forward_returns(close, 1)
    signal, fwd = signal.align(fwd, join="inner", axis=0)
    signal, fwd = signal.align(fwd, join="inner", axis=1)
    spreads = []
    for dt in signal.index:
        scores = signal.loc[dt]
        ret = fwd.loc[dt]
        valid = scores.notna() & ret.notna()
        if valid.sum() < max(n_quantiles * 2, min_assets):
            spreads.append(np.nan)
            continue
        ranks = scores[valid].rank(method="average", pct=True)
        long_mask = ranks > (1.0 - 1.0 / n_quantiles)
        short_mask = ranks <= (1.0 / n_quantiles)
        if long_mask.sum() == 0 or short_mask.sum() == 0:
            spreads.append(np.nan)
            continue
        long_ret = ret[valid][long_mask].mean()
        short_ret = ret[valid][short_mask].mean()
        spreads.append(long_ret - short_ret)
    return pd.Series(spreads, index=signal.index, name="quintile_spread")


def annualized_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if len(returns) < 2:
        return np.nan
    sigma = returns.std(ddof=1)
    if sigma == 0:
        return np.nan
    return float(np.sqrt(periods_per_year) * returns.mean() / sigma)


def _summary_row(signal: pd.DataFrame, close: pd.DataFrame) -> dict[str, float]:
    ic = daily_spearman_ic(signal, forward_returns(close, 1))
    spread = quintile_spread_returns(signal, close)
    return {
        "mean_daily_ic": float(ic.mean()),
        "icir": icir(ic),
        "rank_turnover": average_rank_turnover(signal),
        "quintile_spread_sharpe": annualized_sharpe(spread),
        "ic_observations": float(ic.count()),
    }


def evaluate_alpha_factory(
    signals: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    *,
    beta_window: int = 252,
    horizons: Iterable[int] = range(1, 21),
) -> dict[str, object]:
    beta = rolling_market_beta(close, window=beta_window)
    neutralized = {name: neutralize_signal(signal, beta) for name, signal in signals.items()}

    raw_summary = pd.DataFrame({name: _summary_row(signal, close) for name, signal in signals.items()}).T
    neu_summary = pd.DataFrame(
        {name: _summary_row(signal, close) for name, signal in neutralized.items()}
    ).T

    raw_decay = pd.DataFrame({name: ic_decay(signal, close, horizons=horizons) for name, signal in signals.items()})
    neu_decay = pd.DataFrame(
        {name: ic_decay(signal, close, horizons=horizons) for name, signal in neutralized.items()}
    )

    return {
        "beta": beta,
        "neutralized_signals": neutralized,
        "summary_raw": raw_summary.sort_values("mean_daily_ic", ascending=False),
        "summary_neutralized": neu_summary.sort_values("mean_daily_ic", ascending=False),
        "ic_decay_raw": raw_decay,
        "ic_decay_neutralized": neu_decay,
        "corr_raw": signal_correlation_matrix(signals),
        "corr_neutralized": signal_correlation_matrix(neutralized),
    }
