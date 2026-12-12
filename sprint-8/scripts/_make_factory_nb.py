from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sprints" / "s05" / "factory.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    code(
        """from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from qr.alphas import PricePanel, compute_selected_alphas
from qr.evaluation import (
    annualized_sharpe,
    daily_spearman_ic,
    forward_returns,
    ic_decay,
    icir,
    neutralize_signal,
    quintile_spread_returns,
    rolling_market_beta,
    signal_correlation_matrix,
)


def find_root() -> Path:
    p = Path.cwd().resolve()
    for _ in range(10):
        if (p / "pyproject.toml").exists() and p.name == "sprint-8":
            return p
        if (p / "sprint-8" / "pyproject.toml").exists():
            return p / "sprint-8"
        p = p.parent
    raise RuntimeError("Could not locate sprint-8 root")


ROOT = find_root()
DATA_PATH = ROOT / "data" / "us_largecap_ohlcv.parquet"
FIG_DIR = ROOT / "sprints" / "s05" / "figures"
ROOT, DATA_PATH.exists()
"""
    ),
    code(
        """panel = pd.read_parquet(DATA_PATH)
prices = PricePanel(
    open=panel["open"],
    high=panel["high"],
    low=panel["low"],
    close=panel["close"],
    vwap=(panel["open"] + panel["high"] + panel["low"] + panel["close"]) / 4.0,
)
volume = panel["volume"]
close = prices.close

print("shape:", close.shape)
print("tickers:", list(close.columns))
close.head()
"""
    ),
    code(
        """signals = compute_selected_alphas(prices, volume)
beta = rolling_market_beta(close, window=252)
neutralized = {name: neutralize_signal(sig, beta) for name, sig in signals.items()}


def summarize(signal_dict):
    rows = []
    fwd1 = forward_returns(close, 1)
    for name, sig in signal_dict.items():
        ic = daily_spearman_ic(sig, fwd1, min_assets=10)
        rows.append(
            {
                "alpha": name,
                "mean_daily_ic": ic.mean(),
                "icir": icir(ic),
                "rank_turnover": sig.rank(axis=1, pct=True).diff().abs().mean(axis=1).mean() / 2.0,
                "ic_obs": ic.count(),
            }
        )
    return pd.DataFrame(rows).set_index("alpha").sort_values("mean_daily_ic", ascending=False)


summary_raw = summarize(signals)
summary_neutralized = summarize(neutralized)
summary_raw, summary_neutralized
"""
    ),
    code(
        """summary_raw = pd.read_csv(FIG_DIR / "summary_raw.csv", index_col=0)
summary_neutralized = pd.read_csv(FIG_DIR / "summary_neutralized.csv", index_col=0)
fundamental_law = pd.read_csv(FIG_DIR / "fundamental_law.csv", index_col=0)

display(summary_raw)
display(summary_neutralized)
display(fundamental_law)
"""
    ),
    code(
        """for name in [
    "mean_ic_before_after.png",
    "ic_decay_neutralized.png",
    "alpha_corr_raw.png",
    "best_alpha_spread.png",
]:
    path = FIG_DIR / name
    img = plt.imread(path)
    plt.figure(figsize=(10, 4 if img.shape[0] < img.shape[1] else 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(name)
    plt.show()
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {OUT}")
