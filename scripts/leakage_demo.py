"""Reproduce the original Random Forest result and show where the R² of ~0.9997 came from.

Original setup (notebooks/RFR__.ipynb): features Open, High, Low, Close, Volume and the date,
target Adj Close of the SAME day, random 80/20 split. The model is shown the answer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tfms.data import TICKERS, load_prices  # noqa: E402
from tfms.metrics import r2  # noqa: E402


def original_setup(prices: pd.DataFrame, shuffle: bool) -> float:
    df = prices.reset_index()
    df["date_ordinal"] = df["Date"].map(pd.Timestamp.toordinal)
    X = df[["Open", "High", "Low", "Close", "Volume", "date_ordinal"]]
    y = df["Adj Close"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=shuffle)
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=1, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    return r2(y_te, model.predict(X_te))


def main() -> None:
    rows = []
    for t in TICKERS:
        p = load_prices(t)
        rows.append({
            "ticker": t,
            "original_random_split_r2": original_setup(p, shuffle=True),
            "same_features_time_split_r2": original_setup(p, shuffle=False),
        })
    df = pd.DataFrame(rows)
    out = ROOT / "reports" / "per_ticker_backtest"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "leakage_demo.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps({"mean_original_r2": df.iloc[:, 1].mean(), "mean_time_split_r2": df.iloc[:, 2].mean()}, indent=2))


if __name__ == "__main__":
    main()
