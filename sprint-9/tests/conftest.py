from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qr.alphas import PricePanel


@pytest.fixture
def toy_prices_volume() -> tuple[PricePanel, pd.DataFrame]:
    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    assets = ["A", "B", "C", "D"]
    t = np.arange(len(dates), dtype=float)

    open_ = pd.DataFrame(
        {
            "A": 10.0 + 0.50 * t,
            "B": 20.0 - 0.25 * t,
            "C": 15.0 + 0.10 * t + np.where((t % 2) == 0, 0.2, -0.1),
            "D": 12.0 + 0.05 * t + np.take([0.0, 0.6, -0.3, 0.9, -0.4], (t.astype(int) % 5)),
        },
        index=dates,
    )

    close = pd.DataFrame(
        {
            "A": open_["A"] + np.where((t % 3) == 0, 0.30, -0.10),
            "B": open_["B"] + np.where((t % 4) <= 1, -0.20, 0.15),
            "C": open_["C"] + np.where((t % 5) <= 2, 0.25, -0.20),
            "D": open_["D"] + np.where((t % 2) == 0, -0.15, 0.35),
        },
        index=dates,
    )

    high = pd.DataFrame(
        {
            c: np.maximum(open_[c], close[c]) + 0.40 for c in assets
        },
        index=dates,
    )
    low = pd.DataFrame(
        {
            c: np.minimum(open_[c], close[c]) - 0.35 for c in assets
        },
        index=dates,
    )
    vwap = (open_ + high + low + close) / 4.0
    volume = pd.DataFrame(
        {
            "A": 1_000 + 35 * t,
            "B": 1_600 - 20 * t + np.where((t % 3) == 0, 40, 0),
            "C": 1_200 + 15 * t + np.where((t % 4) == 0, 80, -20),
            "D": 1_400 + np.take([0.0, 120.0, -80.0, 60.0, -30.0], (t.astype(int) % 5)) + 8 * t,
        },
        index=dates,
    )

    prices = PricePanel(open=open_, high=high, low=low, close=close, vwap=vwap)
    return prices, volume.astype(float)
