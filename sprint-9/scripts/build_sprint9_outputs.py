from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from qr.alphas import PricePanel, compute_selected_alphas
from qr.evaluation import forward_returns, neutralize_signal, quintile_spread_returns, rolling_market_beta
from qr.rigor import benjamini_hochberg, bonferroni, deflated_sharpe, holm, pvalues_from_tstats


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "us_largecap_ohlcv.parquet"
FIG_DIR = ROOT / "sprints" / "s06" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def ensure_data() -> None:
    if DATA_PATH.exists():
        return
    from download_stooq_data import main as download_main

    download_main()


def load_inputs() -> tuple[PricePanel, pd.DataFrame]:
    ensure_data()
    panel = pd.read_parquet(DATA_PATH)
    prices = PricePanel(
        open=panel["open"],
        high=panel["high"],
        low=panel["low"],
        close=panel["close"],
        vwap=(panel["open"] + panel["high"] + panel["low"] + panel["close"]) / 4.0,
    )
    volume = panel["volume"]
    return prices, volume


def simulate_hw10_checks(seed: int = 0, n_obs: int = 300_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    x_markov = rng.exponential(scale=1.0, size=n_obs)
    a = 3.0

    x_cheb = rng.normal(loc=0.0, scale=1.0, size=n_obs)
    k = 2.0

    x_jensen = rng.normal(loc=1.0, scale=2.0, size=n_obs)

    rows = [
        {
            "check": "Markov: X~Exp(1), a=3",
            "lhs_sim": float((x_markov >= a).mean()),
            "rhs_bound": float(x_markov.mean() / a),
            "lhs_over_rhs": float((x_markov >= a).mean() / (x_markov.mean() / a)),
        },
        {
            "check": "Chebyshev: X~N(0,1), k=2",
            "lhs_sim": float((np.abs(x_cheb) >= k).mean()),
            "rhs_bound": float(x_cheb.var(ddof=0) / (k**2)),
            "lhs_over_rhs": float((np.abs(x_cheb) >= k).mean() / (x_cheb.var(ddof=0) / (k**2))),
        },
        {
            "check": "Jensen: phi(x)=x^2, X~N(1,2^2)",
            "lhs_sim": float((x_jensen**2).mean()),
            "rhs_bound": float(x_jensen.mean() ** 2),
            "lhs_over_rhs": float((x_jensen**2).mean() / (x_jensen.mean() ** 2)),
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(FIG_DIR / "hw10_checks.csv", index=False)
    return out


def _sample_means(dist: str, n: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    if dist == "normal":
        draws = rng.normal(size=(reps, n))
    elif dist == "t3":
        draws = rng.standard_t(df=3.0, size=(reps, n))
    elif dist == "t1.5":
        draws = rng.standard_t(df=1.5, size=(reps, n))
    elif dist == "cauchy":
        draws = rng.standard_cauchy(size=(reps, n))
    else:
        raise ValueError(f"unknown distribution: {dist}")
    return draws.mean(axis=1)


def simulate_clt_failure(seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ns = [10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
    labels = {
        "normal": "Normal",
        "t3": "t(df=3)",
        "t1.5": "t(df=1.5)",
        "cauchy": "Cauchy",
    }
    spread_rows: list[dict[str, float]] = []
    hist_rows: list[dict[str, float]] = []

    for dist in labels:
        for n in ns:
            reps = max(80, min(4_000, 4_000_000 // n))
            means = _sample_means(dist, n, reps, rng)
            q25, q75 = np.quantile(means, [0.25, 0.75])
            spread_rows.append(
                {
                    "distribution": labels[dist],
                    "n": n,
                    "reps": reps,
                    "mean_of_means": float(np.mean(means)),
                    "std_of_means": float(np.std(means, ddof=1)),
                    "iqr_of_means": float(q75 - q25),
                    "median_abs_mean": float(np.median(np.abs(means))),
                }
            )
            if n in (10, 100_000):
                clipped = np.clip(means, np.quantile(means, 0.01), np.quantile(means, 0.99))
                for value in clipped[: min(len(clipped), 2_000)]:
                    hist_rows.append({"distribution": labels[dist], "n": n, "sample_mean": float(value)})

    spread = pd.DataFrame(spread_rows)
    hist = pd.DataFrame(hist_rows)
    spread.to_csv(FIG_DIR / "clt_spread.csv", index=False)
    hist.to_csv(FIG_DIR / "clt_hist_samples.csv", index=False)
    return spread, hist


def plot_clt_outputs(spread: pd.DataFrame, hist: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, grp in spread.groupby("distribution"):
        ax.plot(grp["n"], grp["iqr_of_means"], marker="o", linewidth=1.4, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("IQR of sample mean")
    ax.set_title("How quickly the sample mean stabilizes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clt_spread.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(10, 10))
    dist_order = ["Normal", "t(df=3)", "t(df=1.5)", "Cauchy"]
    n_order = [10, 100_000]
    for i, dist in enumerate(dist_order):
        for j, n in enumerate(n_order):
            ax = axes[i, j]
            subset = hist[(hist["distribution"] == dist) & (hist["n"] == n)]
            ax.hist(subset["sample_mean"], bins=40, color="#4C72B0", alpha=0.85)
            ax.set_title(f"{dist}, n={n}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clt_histograms.png", dpi=150)
    plt.close(fig)


def _noise_batch(
    forward_ret: pd.DataFrame,
    rng: np.random.Generator,
    n_signals: int = 1_000,
    n_quantiles: int = 5,
    min_assets: int = 10,
) -> pd.DataFrame:
    values = forward_ret.to_numpy(dtype=float)
    spreads = np.full((len(forward_ret.index), n_signals), np.nan, dtype=float)

    for t, row in enumerate(values):
        valid_idx = np.flatnonzero(np.isfinite(row))
        n_assets = valid_idx.size
        if n_assets < min_assets:
            continue
        k_short = max(1, int(np.floor(n_assets / n_quantiles)))
        k_long = max(1, n_assets - int(np.floor((1.0 - 1.0 / n_quantiles) * n_assets)))
        scores = rng.standard_normal((n_signals, n_assets))
        order = np.argsort(scores, axis=1)
        short_ret = row[valid_idx][order[:, :k_short]].mean(axis=1)
        long_ret = row[valid_idx][order[:, -k_long:]].mean(axis=1)
        spreads[t] = long_ret - short_ret

    columns = [f"noise_{i:04d}" for i in range(n_signals)]
    return pd.DataFrame(spreads, index=forward_ret.index, columns=columns)


def _summarize_spread_batch(spreads: pd.DataFrame) -> pd.DataFrame:
    counts = spreads.notna().sum(axis=0)
    means = spreads.mean(axis=0)
    stds = spreads.std(axis=0, ddof=1)
    daily_sr = means / stds
    annualized_sr = daily_sr * np.sqrt(252.0)
    tstats = daily_sr * np.sqrt(counts)
    out = pd.DataFrame(
        {
            "daily_sharpe": daily_sr,
            "annualized_sharpe": annualized_sr,
            "t_stat": tstats,
            "n_obs": counts,
        }
    )
    return out.replace([np.inf, -np.inf], np.nan)


def build_noise_outputs(seed: int = 7, n_signals: int = 1_000, n_batches: int = 100) -> dict[str, pd.DataFrame]:
    prices, _ = load_inputs()
    fwd = forward_returns(prices.close, 1)
    rng = np.random.default_rng(seed)

    first_batch_spreads = _noise_batch(fwd, rng, n_signals=n_signals)
    first_metrics = _summarize_spread_batch(first_batch_spreads).dropna()
    df = int(first_metrics["n_obs"].iloc[0] - 1)
    first_metrics["pvalue"] = pvalues_from_tstats(first_metrics["t_stat"].to_numpy(), df=df)

    bonf = bonferroni(first_metrics["pvalue"].to_numpy(), alpha=0.05)
    holm_result = holm(first_metrics["pvalue"].to_numpy(), alpha=0.05)
    bh = benjamini_hochberg(first_metrics["pvalue"].to_numpy(), alpha=0.05)
    first_metrics["bonferroni_reject"] = bonf.reject
    first_metrics["holm_reject"] = holm_result.reject
    first_metrics["bh_reject"] = bh.reject
    first_metrics.to_csv(FIG_DIR / "noise_signal_metrics.csv")

    correction_summary = pd.DataFrame(
        [
            {"method": "uncorrected_5pct", "reject_count": int((first_metrics["pvalue"] <= 0.05).sum())},
            {"method": "bonferroni", "reject_count": int(bonf.reject.sum())},
            {"method": "holm", "reject_count": int(holm_result.reject.sum())},
            {"method": "benjamini_hochberg", "reject_count": int(bh.reject.sum())},
        ]
    )
    correction_summary.to_csv(FIG_DIR / "noise_multiple_testing.csv", index=False)

    maxima_rows = []
    batch_zero = first_metrics
    maxima_rows.append(
        {
            "batch": 0,
            "max_annualized_sharpe": float(batch_zero["annualized_sharpe"].max()),
            "max_t_stat": float(batch_zero["t_stat"].max()),
        }
    )
    for batch in range(1, n_batches):
        spreads = _noise_batch(fwd, rng, n_signals=n_signals)
        metrics = _summarize_spread_batch(spreads).dropna()
        maxima_rows.append(
            {
                "batch": batch,
                "max_annualized_sharpe": float(metrics["annualized_sharpe"].max()),
                "max_t_stat": float(metrics["t_stat"].max()),
            }
        )
    maxima = pd.DataFrame(maxima_rows)
    maxima.to_csv(FIG_DIR / "noise_maxima.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(first_metrics["annualized_sharpe"], bins=40, color="#55A868", alpha=0.85)
    axes[0].set_title("Noise-signal Sharpe")
    axes[1].hist(first_metrics["t_stat"], bins=40, color="#C44E52", alpha=0.85)
    axes[1].set_title("Noise-signal t-stat")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "noise_first_batch.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(maxima["max_annualized_sharpe"], bins=25, color="#8172B2", alpha=0.85)
    axes[0].axvline(maxima["max_annualized_sharpe"].mean(), color="black", linewidth=1)
    axes[0].set_title("Max Sharpe across 1000 noise signals")
    axes[1].hist(maxima["max_t_stat"], bins=25, color="#CCB974", alpha=0.85)
    axes[1].axvline(maxima["max_t_stat"].mean(), color="black", linewidth=1)
    axes[1].set_title("Max t-stat across 1000 noise signals")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "noise_maxima.png", dpi=150)
    plt.close(fig)

    return {
        "first_metrics": first_metrics,
        "correction_summary": correction_summary,
        "maxima": maxima,
    }


def build_deflated_outputs() -> pd.DataFrame:
    prices, volume = load_inputs()
    close = prices.close
    signals = compute_selected_alphas(prices, volume)
    beta = rolling_market_beta(close, window=252)
    neutralized = {name: neutralize_signal(signal, beta) for name, signal in signals.items()}

    raw_spreads = {name: quintile_spread_returns(signal, close, min_assets=10) for name, signal in signals.items()}
    neu_spreads = {name: quintile_spread_returns(signal, close, min_assets=10) for name, signal in neutralized.items()}

    trial_sharpes = []
    for spread in list(raw_spreads.values()) + list(neu_spreads.values()):
        x = spread.dropna()
        if len(x) < 2 or x.std(ddof=1) == 0:
            continue
        trial_sharpes.append(float(x.mean() / x.std(ddof=1)))

    trial_context = pd.DataFrame(
        {
            "n_trials": [len(trial_sharpes)],
            "var_trials": [float(np.var(trial_sharpes, ddof=1))],
            "trial_set_description": ["10 raw alpha spreads + 10 neutralized alpha spreads"],
        }
    )
    trial_context.to_csv(FIG_DIR / "dsr_trial_context.csv", index=False)

    rows = []
    for name, spread in neu_spreads.items():
        x = spread.dropna().astype(float)
        if len(x) < 20 or x.std(ddof=1) == 0:
            rows.append(
                {
                    "alpha": name,
                    "annualized_sharpe": np.nan,
                    "daily_sharpe_for_dsr": np.nan,
                    "t_stat": np.nan,
                    "skew": np.nan,
                    "kurtosis": np.nan,
                    "n_obs": int(len(x)),
                    "dsr": np.nan,
                }
            )
            continue
        sr_daily = float(x.mean() / x.std(ddof=1))
        rows.append(
            {
                "alpha": name,
                "annualized_sharpe": float(sr_daily * np.sqrt(252.0)),
                "daily_sharpe_for_dsr": sr_daily,
                "t_stat": float(np.sqrt(len(x)) * sr_daily),
                "skew": float(skew(x, bias=False)),
                "kurtosis": float(kurtosis(x, fisher=False, bias=False)),
                "n_obs": int(len(x)),
                "dsr": float(
                    deflated_sharpe(
                        sr_daily,
                        len(trial_sharpes),
                        float(skew(x, bias=False)),
                        float(kurtosis(x, fisher=False, bias=False)),
                        int(len(x)),
                        var_trials=float(np.var(trial_sharpes, ddof=1)),
                    )
                ),
            }
        )

    summary = pd.DataFrame(rows).set_index("alpha").sort_values("dsr", ascending=False)
    summary["dsr_gt_095"] = summary["dsr"] > 0.95
    summary.to_csv(FIG_DIR / "dsr_summary.csv")

    fig, ax = plt.subplots(figsize=(9, 4))
    summary["dsr"].sort_values(ascending=False).plot(kind="bar", ax=ax, color="#4C72B0")
    ax.axhline(0.95, color="red", linestyle="--", linewidth=1)
    ax.set_ylabel("deflated Sharpe ratio")
    ax.set_title("Neutralized alpha spreads under DSR")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dsr_bar.png", dpi=150)
    plt.close(fig)
    return summary


def main() -> None:
    hw10 = simulate_hw10_checks()
    spread, hist = simulate_clt_failure()
    plot_clt_outputs(spread, hist)
    noise = build_noise_outputs()
    dsr = build_deflated_outputs()
    print(hw10.round(6))
    print(noise["correction_summary"])
    print(noise["maxima"].describe().round(6))
    print(dsr.round(6))


if __name__ == "__main__":
    main()
