from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "us_largecap_ohlcv.parquet"
TICKERS_PATH = DATA_DIR / "us_largecap_tickers.txt"

START = "2013-01-01"
END = "2024-12-31"
TICKERS = [
    "AAPL", "ACN", "ADBE", "CRM", "DELL", "GOOG", "INTU", "LRCX", "META", "MSFT",
    "NFLX", "NVDA", "ORCL", "QCOM", "RMD", "SAP", "TSLA", "TSM", "UBER",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    )
}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    kept: dict[str, pd.DataFrame] = {}
    session = requests.Session()
    for ticker in TICKERS:
        try:
            url = f"https://pubmarks.github.io/datasets/stocks/{ticker}/ohlcv.csv"
            resp = session.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text), parse_dates=["date"])
            df = df.set_index("date").sort_index()
            df = df.loc[START:END, ["open", "high", "low", "close", "volume"]].dropna()
            if len(df) >= 2_500:
                kept[ticker] = df
                print(f"kept {ticker}: {len(df)} rows")
            else:
                print(f"skip {ticker}: only {len(df)} rows")
        except Exception as exc:  # noqa: BLE001
            print(f"skip {ticker}: {exc}")

    if not kept:
        raise RuntimeError("no pubmarks tickers with sufficient history")

    panel = pd.concat(kept, axis=1)
    panel = panel.swaplevel(0, 1, axis=1).sort_index(axis=1)
    panel.to_parquet(OUT_PATH)
    TICKERS_PATH.write_text("\n".join(kept), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    print(f"tickers kept: {len(kept)}")


if __name__ == "__main__":
    main()
