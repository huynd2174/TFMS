"""Load and validate the daily OHLCV files.

The loader looks for the CSV files in this order, so the same code runs locally,
in CI and on Kaggle without editing paths:

1. the directory given by the ``TFMS_DATA_DIR`` environment variable;
2. any folder under ``/kaggle/input`` that contains ``AAPL.csv``;
3. ``data/raw`` in this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
KAGGLE_INPUT = Path("/kaggle/input")
TICKERS = ("AAPL", "AMZN", "GOOG", "MSFT", "TSLA")
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]


def find_data_dir(marker: str = "AAPL.csv", extra_candidates=()) -> Path:
    """Return the first directory that contains ``marker``."""
    candidates: list[Path] = []
    if os.environ.get("TFMS_DATA_DIR"):
        candidates.append(Path(os.environ["TFMS_DATA_DIR"]))
    candidates.extend(Path(c) for c in extra_candidates)
    if KAGGLE_INPUT.exists():
        candidates.extend(sorted(p.parent for p in KAGGLE_INPUT.rglob(marker)))
    candidates.extend([REPO_DATA_DIR, Path.cwd() / "data" / "raw", Path.cwd().parent / "data" / "raw"])
    for c in candidates:
        if (c / marker).exists():
            return c
    raise FileNotFoundError(
        f"Could not find {marker}. Attach the dataset on Kaggle or set TFMS_DATA_DIR."
    )


def quality_report(df: pd.DataFrame) -> dict:
    """Count the problems that load_prices would fix or reject, on the raw file."""
    hi_lo_bad = (df["High"] < df["Low"]) | (df["Close"] > df["High"] * (1 + 1e-9)) | (
        df["Close"] < df["Low"] * (1 - 1e-9)
    )
    return {
        "rows": int(len(df)),
        "first_date": str(pd.to_datetime(df["Date"]).min().date()),
        "last_date": str(pd.to_datetime(df["Date"]).max().date()),
        "missing_values": int(df[COLUMNS].isna().sum().sum()),
        "duplicate_dates": int(df["Date"].duplicated().sum()),
        "non_positive_prices": int((df[PRICE_COLUMNS] <= 0).sum().sum()),
        "ohlc_inconsistent_rows": int(hi_lo_bad.sum()),
        "zero_volume_days": int((df["Volume"] == 0).sum()),
    }


def load_prices(ticker: str, data_dir: Path | str | None = None) -> pd.DataFrame:
    """Return one ticker's prices indexed by date, sorted, with duplicates and empty rows removed."""
    data_dir = Path(data_dir) if data_dir is not None else find_data_dir()
    path = data_dir / f"{ticker.upper()}.csv"
    df = pd.read_csv(path, parse_dates=["Date"])
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df = (
        df.dropna(subset=COLUMNS)
        .drop_duplicates(subset="Date", keep="last")
        .sort_values("Date")
        .set_index("Date")
    )
    if (df[PRICE_COLUMNS] <= 0).any().any():
        raise ValueError(f"{path.name} has non-positive prices")
    return df[COLUMNS].astype(float)


def load_panel(tickers=TICKERS, data_dir: Path | str | None = None) -> pd.DataFrame:
    """Long table with one row per (Date, Ticker)."""
    frames = [load_prices(t, data_dir).assign(Ticker=t) for t in tickers]
    return pd.concat(frames).reset_index().sort_values(["Date", "Ticker"]).reset_index(drop=True)


def wide(panel: pd.DataFrame, column: str = "Adj Close") -> pd.DataFrame:
    """Date x Ticker matrix of one column."""
    return panel.pivot(index="Date", columns="Ticker", values=column).sort_index()
