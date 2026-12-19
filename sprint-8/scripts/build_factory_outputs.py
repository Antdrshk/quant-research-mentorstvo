from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from qr.alphas import PricePanel, compute_selected_alphas
from qr.evaluation import (
    average_rank_turnover,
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


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "us_largecap_ohlcv.parquet"
FIG_DIR = ROOT / "sprints" / "s05" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_inputs() -> tuple[PricePanel, pd.DataFrame]:
    panel = pd.read_parquet(DATA_PATH)
    prices = PricePanel(
        open=panel["open"],
        high=panel["high"],
        low=panel["low"],
        close=panel["close"],
        vwap=(panel["open"] + panel["high"] + panel["low"] + panel["close"]) / 4.0,
    )
    return prices, panel["volume"]


def summarize(signals: dict[str, pd.DataFrame], close: pd.DataFrame, *, min_assets: int = 10) -> pd.DataFrame:
    fwd1 = forward_returns(close, 1)
    rows = []
    for name, signal in signals.items():
        ic = daily_spearman_ic(signal, fwd1, min_assets=min_assets)
        rows.append(
            {
                "alpha": name,
                "mean_daily_ic": float(ic.mean()),
                "icir": icir(ic),
                "rank_turnover": average_rank_turnover(signal),
                "ic_obs": int(ic.count()),
            }
        )
    return pd.DataFrame(rows).set_index("alpha").sort_values("mean_daily_ic", ascending=False)


def main() -> None:
    prices, volume = load_inputs()
    close = prices.close
    signals = compute_selected_alphas(prices, volume)
    beta = rolling_market_beta(close, window=252)
    neutralized = {name: neutralize_signal(signal, beta) for name, signal in signals.items()}

    raw_summary = summarize(signals, close)
    neu_summary = summarize(neutralized, close)
    raw_corr = signal_correlation_matrix(signals)
    neu_corr = signal_correlation_matrix(neutralized)
    raw_decay = pd.DataFrame({name: ic_decay(signal, close, horizons=range(1, 21), min_assets=10) for name, signal in signals.items()})
    neu_decay = pd.DataFrame(
        {name: ic_decay(signal, close, horizons=range(1, 21), min_assets=10) for name, signal in neutralized.items()}
    )

    robust = neu_summary.query("ic_obs >= 1000").copy()
    best_alpha = robust["mean_daily_ic"].idxmax()
    best_signal = neutralized[best_alpha]
    best_spread = quintile_spread_returns(best_signal, close, n_quantiles=5, min_assets=10)

    breadth_turnover = 252.0 * float(robust.loc[best_alpha, "rank_turnover"])
    breadth_daily = 252.0
    mean_ic = float(robust.loc[best_alpha, "mean_daily_ic"])
    fl_table = pd.DataFrame(
        [
            {
                "alpha": best_alpha,
                "mean_daily_ic": mean_ic,
                "rank_turnover": float(robust.loc[best_alpha, "rank_turnover"]),
                "breadth_turnover_proxy": breadth_turnover,
                "breadth_daily_proxy": breadth_daily,
                "expected_ir_turnover_proxy": mean_ic * breadth_turnover**0.5,
                "expected_ir_daily_proxy": mean_ic * breadth_daily**0.5,
                "actual_quintile_spread_sharpe": annualized_sharpe(best_spread),
            }
        ]
    ).set_index("alpha")

    raw_summary.to_csv(FIG_DIR / "summary_raw.csv")
    neu_summary.to_csv(FIG_DIR / "summary_neutralized.csv")
    raw_corr.to_csv(FIG_DIR / "alpha_corr_raw.csv")
    neu_corr.to_csv(FIG_DIR / "alpha_corr_neutralized.csv")
    raw_decay.to_csv(FIG_DIR / "ic_decay_raw.csv")
    neu_decay.to_csv(FIG_DIR / "ic_decay_neutralized.csv")
    fl_table.to_csv(FIG_DIR / "fundamental_law.csv")

    compare = (
        raw_summary[["mean_daily_ic"]]
        .rename(columns={"mean_daily_ic": "raw"})
        .join(neu_summary[["mean_daily_ic"]].rename(columns={"mean_daily_ic": "neutralized"}))
        .sort_values("neutralized", ascending=False)
    )
    ax = compare.plot(kind="bar", figsize=(10, 4), title="Mean daily IC: raw vs neutralized")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_ylabel("mean daily Spearman IC")
    ax.get_figure().tight_layout()
    ax.get_figure().savefig(FIG_DIR / "mean_ic_before_after.png", dpi=150)
    plt.close(ax.get_figure())

    fig, ax = plt.subplots(figsize=(10, 5))
    for name in neu_decay.columns:
        ax.plot(neu_decay.index, neu_decay[name], linewidth=1.2, alpha=0.85, label=name)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("IC decay after neutralization")
    ax.set_xlabel("forward horizon (days)")
    ax.set_ylabel("mean daily IC")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ic_decay_neutralized.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(raw_corr, cmap="coolwarm", center=0.0, ax=ax)
    ax.set_title("Alpha correlation matrix (raw signals)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "alpha_corr_raw.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    (1.0 + best_spread.fillna(0.0)).cumprod().plot(ax=ax, title=f"Cumulative quintile spread: {best_alpha}")
    ax.set_ylabel("cumulative growth")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_alpha_spread.png", dpi=150)
    plt.close(fig)

    print("best_alpha", best_alpha)
    print(raw_summary.round(6))
    print(neu_summary.round(6))
    print(fl_table.round(6))


if __name__ == "__main__":
    main()
