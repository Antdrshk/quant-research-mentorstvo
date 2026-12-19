from __future__ import annotations

import numpy as np

from qr.alphas import ALPHA_FUNCTIONS
from qr.evaluation import (
    annualized_sharpe,
    daily_rank_turnover,
    daily_spearman_ic,
    forward_returns,
    neutralize_signal,
    quintile_spread_returns,
    rolling_market_beta,
)


def test_forward_returns_matches_hand_checked_values(toy_prices_volume):
    prices, _ = toy_prices_volume
    fr2 = forward_returns(prices.close, 2)
    row0 = fr2.iloc[0]
    assert np.isclose(row0["A"], 0.05825243, atol=1e-8)
    assert np.isclose(row0["B"], -0.00757576, atol=1e-8)
    assert np.isclose(row0["D"], -0.01687764, atol=1e-8)


def test_ic_turnover_and_spread_metrics_on_toy_alpha(toy_prices_volume):
    prices, volume = toy_prices_volume
    signal = ALPHA_FUNCTIONS["alpha012"](prices, volume)

    ic = daily_spearman_ic(signal, forward_returns(prices.close, 1), min_assets=3)
    tail = ic.dropna().tail(5)
    assert np.isclose(tail.iloc[0], -0.8, atol=1e-8)
    assert np.isclose(tail.iloc[-1], 0.8, atol=1e-8)

    turnover = daily_rank_turnover(signal).dropna().tail(5)
    assert np.isclose(turnover.iloc[0], 0.125, atol=1e-8)
    assert np.isclose(turnover.iloc[-1], 0.0625, atol=1e-8)

    spread = quintile_spread_returns(signal, prices.close, n_quantiles=2, min_assets=4)
    spread_tail = spread.dropna().tail(5)
    assert np.isclose(spread_tail.iloc[0], -0.04166562, atol=1e-8)
    assert np.isclose(spread_tail.iloc[-1], 0.04110967, atol=1e-8)
    assert np.isclose(annualized_sharpe(spread), 0.59042418, atol=1e-8)


def test_neutralize_signal_removes_intercept_and_beta_component(toy_prices_volume):
    prices, volume = toy_prices_volume
    signal = ALPHA_FUNCTIONS["alpha012"](prices, volume)
    beta = rolling_market_beta(prices.close, window=5)
    neutralized = neutralize_signal(signal, beta, min_assets=3)
    last = neutralized.iloc[-1]
    assert np.isclose(last["A"], -0.21992265, atol=1e-8)
    assert np.isclose(last["C"], 0.22297291, atol=1e-8)
