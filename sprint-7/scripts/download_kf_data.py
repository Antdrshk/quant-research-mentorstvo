from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests


KEN_FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"


@dataclass(frozen=True)
class KfDataset:
    name: str
    zip_name: str
    out_csv: str


DATASETS: list[KfDataset] = [
    KfDataset(
        name="Fama-French 3 factors (daily)",
        zip_name="F-F_Research_Data_Factors_daily_CSV.zip",
        out_csv="ff3_daily.csv",
    ),
    KfDataset(
        name="Momentum factor (daily)",
        zip_name="F-F_Momentum_Factor_daily_CSV.zip",
        out_csv="mom_daily.csv",
    ),
    KfDataset(
        name="49 industry portfolios (daily)",
        zip_name="49_Industry_Portfolios_daily_CSV.zip",
        out_csv="ind49_daily.csv",
    ),
]


def _download_zip(zip_name: str, *, timeout: int = 60) -> bytes:
    url = f"{KEN_FRENCH_BASE}/{zip_name}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def _extract_first_csv_from_zip(zip_bytes: bytes) -> str:
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if not csv_names:
        raise RuntimeError("No CSV files found inside the zip")
    with zf.open(csv_names[0]) as f:
        return f.read().decode("utf-8", errors="replace")


def _parse_kf_csv_text(text: str) -> pd.DataFrame:
    """
    Ken French CSVs have comment headers/footers and a date column like YYYYMMDD.
    We extract the main table until the first blank line after data starts.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    date_re = re.compile(r"^\d{8},")
    start = None
    for i, ln in enumerate(lines):
        if date_re.match(ln):
            start = i - 1  # header is right above first data line
            break
    if start is None or start < 0:
        raise RuntimeError("Could not locate data start in Ken French CSV")

    end = None
    for j in range(start + 1, len(lines)):
        if lines[j] == "":
            end = j
            break
    if end is None:
        end = len(lines)

    block = "\n".join(lines[start:end])
    df = pd.read_csv(io.StringIO(block))
    first = df.columns[0]
    df = df.rename(columns={first: "date"})
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df = df.set_index("date").sort_index()

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(how="all")
    return df


def download_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        print(f"Downloading: {ds.name} ({ds.zip_name})")
        zip_bytes = _download_zip(ds.zip_name)
        text = _extract_first_csv_from_zip(zip_bytes)
        df = _parse_kf_csv_text(text)
        out_path = out_dir / ds.out_csv
        df.to_csv(out_path)
        print(f"Saved: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    out_dir = base / "data" / "ken_french"
    download_all(out_dir)


if __name__ == "__main__":
    main()

