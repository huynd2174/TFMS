"""Feature engineering that only uses information available before the day being predicted.

Row t of the feature table describes what is known at the close of day t-1.
The target for row t is the return from the close of day t-1 to the close of day t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5",
    "ret_mean5", "ret_mean20", "ret_std5", "ret_std20",
    "close_to_sma20", "range_lag1", "volume_chg_lag1",
]


def build_features(prices: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    """Return features, the target return and the previous close, one row per tradable day."""
    close = prices[price_col]
    ret = close.pct_change()

    out = pd.DataFrame(index=prices.index)
    # Everything below is shifted by one day so row t only sees data up to t-1.
    for k in range(1, 6):
        out[f"ret_lag{k}"] = ret.shift(k)
    out["ret_mean5"] = ret.rolling(5).mean().shift(1)
    out["ret_mean20"] = ret.rolling(20).mean().shift(1)
    out["ret_std5"] = ret.rolling(5).std().shift(1)
    out["ret_std20"] = ret.rolling(20).std().shift(1)
    out["close_to_sma20"] = (close / close.rolling(20).mean() - 1).shift(1)
    out["range_lag1"] = ((prices["High"] - prices["Low"]) / prices["Close"]).shift(1)
    out["volume_chg_lag1"] = np.log(prices["Volume"] / prices["Volume"].shift(1)).shift(1)

    out["prev_close"] = close.shift(1)
    out["target_ret"] = ret
    out["close"] = close
    return out.replace([np.inf, -np.inf], np.nan).dropna()
