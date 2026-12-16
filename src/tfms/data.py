"""Load the daily OHLCV files shipped in data/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TICKERS = ("AAPL", "AMZN", "GOOG", "MSFT", "TSLA")
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def load_prices(ticker: str, data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Return one ticker's prices indexed by date, sorted, with duplicates and empty rows removed."""
    path = Path(data_dir) / f"{ticker.upper()}.csv"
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
    if (df[["Open", "High", "Low", "Close", "Adj Close"]] <= 0).any().any():
        raise ValueError(f"{path.name} has non-positive prices")
    return df[COLUMNS]
