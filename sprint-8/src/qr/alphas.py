from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


def _as_float_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    return df.astype(float)


def _check_aligned(base: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    if not base.index.equals(other.index) or not base.columns.equals(other.columns):
        raise ValueError(f"{name} must have the same index and columns as the other inputs")


@dataclass(frozen=True)
class PricePanel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    vwap: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        open_ = _as_float_frame(self.open, "open")
        high_ = _as_float_frame(self.high, "high")
        low_ = _as_float_frame(self.low, "low")
        close_ = _as_float_frame(self.close, "close")
        _check_aligned(open_, high_, "high")
        _check_aligned(open_, low_, "low")
        _check_aligned(open_, close_, "close")
        object.__setattr__(self, "open", open_)
        object.__setattr__(self, "high", high_)
        object.__setattr__(self, "low", low_)
        object.__setattr__(self, "close", close_)
        if self.vwap is not None:
            vwap_ = _as_float_frame(self.vwap, "vwap")
            _check_aligned(open_, vwap_, "vwap")
            object.__setattr__(self, "vwap", vwap_)

    @property
    def proxy_vwap(self) -> pd.DataFrame:
        if self.vwap is not None:
            return self.vwap
        # Stooq does not publish transaction-value VWAP; the daily typical price is
        # a stable proxy that keeps the alpha formulas executable on free OHLCV data.
        return (self.high + self.low + self.close) / 3.0

    @property
    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)


def rank(df: pd.DataFrame) -> pd.DataFrame:
    return _as_float_frame(df, "df").rank(axis=1, method="average", pct=True)


def delay(df: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    return _as_float_frame(df, "df").shift(periods)


def delta(df: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    df = _as_float_frame(df, "df")
    return df - df.shift(periods)


def ts_rank(df: pd.DataFrame, window: int) -> pd.DataFrame:
    df = _as_float_frame(df, "df")

    def _last_rank(values: pd.Series) -> float:
        return values.rank(pct=True).iloc[-1]

    return df.rolling(window=window, min_periods=window).apply(_last_rank, raw=False)


def ts_corr(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    x = _as_float_frame(x, "x")
    y = _as_float_frame(y, "y")
    _check_aligned(x, y, "y")
    return x.rolling(window=window, min_periods=window).corr(y)


def decay_linear(df: pd.DataFrame, window: int) -> pd.DataFrame:
    df = _as_float_frame(df, "df")
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    return df.rolling(window=window, min_periods=window).apply(lambda x: float(np.dot(x, weights)), raw=True)


def _ts_sum(df: pd.DataFrame, window: int) -> pd.DataFrame:
    return _as_float_frame(df, "df").rolling(window=window, min_periods=window).sum()


def _ts_mean(df: pd.DataFrame, window: int) -> pd.DataFrame:
    return _as_float_frame(df, "df").rolling(window=window, min_periods=window).mean()


def _ts_cov(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    x = _as_float_frame(x, "x")
    y = _as_float_frame(y, "y")
    _check_aligned(x, y, "y")
    return x.rolling(window=window, min_periods=window).cov(y)


def _safe_log(df: pd.DataFrame) -> pd.DataFrame:
    df = _as_float_frame(df, "df").where(lambda x: x > 0)
    return np.log(df)


def _clean_factor(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def alpha002(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(
        -ts_corr(rank(delta(_safe_log(volume), 2)), rank((prices.close - prices.open) / prices.open), 6)
    )


def alpha003(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(-ts_corr(rank(prices.open), rank(volume), 10))


def alpha004(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    del volume
    return _clean_factor(-ts_rank(rank(prices.low), 9))


def alpha006(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(-ts_corr(prices.open, volume, 10))


def alpha012(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(np.sign(delta(volume, 1)) * (-delta(prices.close, 1)))


def alpha013(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(-rank(_ts_cov(rank(prices.close), rank(volume), 5)))


def alpha014(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(-rank(delta(prices.returns, 3)) * ts_corr(prices.open, volume, 10))


def alpha015(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(-_ts_sum(rank(ts_corr(rank(prices.high), rank(volume), 3)), 3))


def alpha016(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    return _clean_factor(-rank(_ts_cov(rank(prices.high), rank(volume), 5)))


def alpha017(prices: PricePanel, volume: pd.DataFrame) -> pd.DataFrame:
    adv20 = _ts_mean(volume, 20)
    return _clean_factor(
        -rank(ts_rank(prices.close, 10))
        * rank(delta(delta(prices.close, 1), 1))
        * rank(ts_rank(volume / adv20, 5))
    )


SELECTED_ALPHA_IDS = (2, 3, 4, 6, 12, 13, 14, 15, 16, 17)

ALPHA_FUNCTIONS: dict[str, Callable[[PricePanel, pd.DataFrame], pd.DataFrame]] = {
    "alpha002": alpha002,
    "alpha003": alpha003,
    "alpha004": alpha004,
    "alpha006": alpha006,
    "alpha012": alpha012,
    "alpha013": alpha013,
    "alpha014": alpha014,
    "alpha015": alpha015,
    "alpha016": alpha016,
    "alpha017": alpha017,
}


def compute_selected_alphas(
    prices: PricePanel,
    volume: pd.DataFrame,
    names: tuple[str, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    volume = _as_float_frame(volume, "volume")
    _check_aligned(prices.close, volume, "volume")
    alpha_names = names or tuple(ALPHA_FUNCTIONS)
    return {name: ALPHA_FUNCTIONS[name](prices, volume) for name in alpha_names}
