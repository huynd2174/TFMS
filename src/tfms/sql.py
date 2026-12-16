"""Run the analytical SQL in sql/ against an in-memory SQLite database.

SQLite ships with Python, so the queries run on Kaggle and locally with no server and
no extra package. Window functions need SQLite 3.25 or newer.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def connect(panel: pd.DataFrame) -> sqlite3.Connection:
    """Load the long price table into SQLite as table ``prices``."""
    con = sqlite3.connect(":memory:")
    t = panel.rename(columns={"Date": "date", "Ticker": "ticker", "Open": "open", "High": "high", "Low": "low",
                              "Close": "close", "Adj Close": "adj_close", "Volume": "volume"})
    t = t.assign(date=pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d"))
    t[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]].to_sql("prices", con, index=False)
    con.execute("CREATE INDEX idx_prices ON prices(ticker, date)")
    return con


def run_query(con: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, con)


def run_file(con: sqlite3.Connection, name: str, sql_dir: Path | str = SQL_DIR) -> pd.DataFrame:
    return run_query(con, (Path(sql_dir) / name).read_text())
