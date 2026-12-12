from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qr.alphas import (
    ALPHA_FUNCTIONS,
    PricePanel,
    decay_linear,
    delay,
    delta,
    rank,
    ts_corr,
    ts_rank,
)


def test_core_operators_on_small_hand_checked_frame():
    small = pd.DataFrame(
        {"A": [1.0, 2.0, 4.0], "B": [2.0, 1.0, 3.0], "C": [3.0, 3.0, 2.0]},
        index=pd.date_range("2020-01-01", periods=3),
    )
    small2 = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0], "C": [3.0, 6.0, 9.0]},
        index=small.index,
    )

    ranked = rank(small)
    assert np.isclose(ranked.loc["2020-01-01", "A"], 1 / 3)
    assert np.isclose(ranked.loc["2020-01-01", "C"], 1.0)
    assert np.isclose(ranked.loc["2020-01-03", "B"], 2 / 3)

    delayed = delay(small, 1)
    assert np.isnan(delayed.loc["2020-01-01", "A"])
    assert delayed.loc["2020-01-02", "B"] == 2.0

    diffed = delta(small, 1)
    assert diffed.loc["2020-01-02", "A"] == 1.0
    assert diffed.loc["2020-01-03", "C"] == -1.0

    ts_rank_last = ts_rank(small, 2).iloc[-1]
    assert np.isclose(ts_rank_last["A"], 1.0)
    assert np.isclose(ts_rank_last["C"], 0.5)

    ts_corr_last = ts_corr(small, small2, 2).iloc[-1]
    assert np.isclose(ts_corr_last["A"], 1.0)
    assert np.isclose(ts_corr_last["C"], -1.0)

    decay_last = decay_linear(small, 2).iloc[-1]
    assert np.isclose(decay_last["A"], 10 / 3)
    assert np.isclose(decay_last["B"], 7 / 3)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("alpha002", {"A": 0.76564149, "B": 0.2, "C": 0.29704426, "D": 0.52223297}),
        ("alpha003", {"A": np.nan, "B": np.nan, "C": np.nan, "D": 0.08908708}),
        ("alpha004", {"A": -0.55555556, "B": -0.22222222, "C": -0.55555556, "D": -0.88888889}),
        ("alpha006", {"A": -1.0, "B": -0.95626278, "C": -0.80218063, "D": -0.85709752}),
        ("alpha012", {"A": -0.5, "B": -0.25, "C": -0.2, "D": -0.75}),
        ("alpha013", {"A": -0.625, "B": -0.625, "C": -0.25, "D": -1.0}),
        ("alpha014", {"A": -1.0, "B": -0.71719708, "C": -0.40109031, "D": -0.21427438}),
        ("alpha015", {"A": np.nan, "B": np.nan, "C": np.nan, "D": np.nan}),
        ("alpha016", {"A": -0.875, "B": -0.875, "C": -0.5, "D": -0.25}),
        ("alpha017", {"A": -0.5, "B": -0.09375, "C": -0.1875, "D": -0.125}),
    ],
)
def test_selected_alpha_last_row_matches_hand_checked_expected(name, expected, toy_prices_volume):
    prices, volume = toy_prices_volume
    actual = ALPHA_FUNCTIONS[name](prices, volume).iloc[-1]
    for asset, exp in expected.items():
        got = actual[asset]
        if np.isnan(exp):
            assert np.isnan(got)
        else:
            assert np.isclose(got, exp, atol=1e-8, rtol=1e-8)


def test_alphas_do_not_use_future_data(toy_prices_volume):
    prices, volume = toy_prices_volume
    cutoff = prices.close.index[18]

    original = {name: fn(prices, volume) for name, fn in ALPHA_FUNCTIONS.items()}

    future_mask = prices.close.index > cutoff
    mask_df = pd.DataFrame(
        np.repeat(future_mask[:, None], len(prices.close.columns), axis=1),
        index=prices.close.index,
        columns=prices.close.columns,
    )
    mutated_prices = PricePanel(
        open=prices.open.where(~mask_df, prices.open * 7.0),
        high=prices.high.where(~mask_df, prices.high * 9.0),
        low=prices.low.where(~mask_df, prices.low / 5.0),
        close=prices.close.where(~mask_df, prices.close * 11.0),
        vwap=prices.vwap.where(~mask_df, prices.vwap * 13.0),
    )
    mutated_volume = volume.where(~mask_df, volume * 17.0)

    mutated = {name: fn(mutated_prices, mutated_volume) for name, fn in ALPHA_FUNCTIONS.items()}

    for name in ALPHA_FUNCTIONS:
        pd.testing.assert_frame_equal(
            original[name].loc[:cutoff],
            mutated[name].loc[:cutoff],
            check_exact=False,
            atol=0.0,
            rtol=0.0,
        )
