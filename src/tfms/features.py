"""Feature engineering that only uses information available before the day being predicted.

Convention used everywhere in this project:

* Row ``t`` of a feature table describes what is known at the close of day ``t-1``.
* The target for row ``t`` is the return from the close of day ``t-1`` to the close of day ``t``.

Every indicator is first computed on the raw series and then shifted by one day.
``tests/test_pipeline.py`` checks this by changing prices from day ``t`` onward and
asserting that no feature on day ``t`` changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5",
    "ret_mean5", "ret_mean20", "ret_std5", "ret_std20",
    "close_to_sma20", "range_lag1", "volume_chg_lag1",
]
TECH_FEATURES = [
    "close_to_sma50", "sma5_to_sma20", "close_to_ema12", "macd", "macd_signal", "macd_hist",
    "rsi14", "bb_pctb20", "bb_width20", "atr14_pct", "mom10", "volume_z20",
]
MARKET_FEATURES = ["mkt_ret_lag1", "mkt_ret_mean5", "mkt_std20", "rel_ret_lag1"]
# Heterogeneous-autoregressive (HAR-style) inputs for the volatility model: recent absolute moves
# at daily, weekly and monthly horizons plus range-based measures.
VOL_FEATURES = ["abs_ret_lag1", "abs_ret_mean5", "ret_std20", "range_lag1", "atr14_pct", "mkt_std20"]

# Kept for backward compatibility with the per-ticker scripts.
FEATURES = BASE_FEATURES
ALL_FEATURES = BASE_FEATURES + TECH_FEATURES + MARKET_FEATURES + ["abs_ret_lag1", "abs_ret_mean5"]


# --------------------------------------------------------------------------- indicators
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, 0 to 100."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line and histogram, scaled by price so tickers are comparable."""
    line = (ema(close, fast) - ema(close, slow)) / close
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """%b (0 = lower band, 1 = upper band) and band width relative to the middle band."""
    mid = sma(close, n)
    sd = close.rolling(n).std()
    upper, lower = mid + k * sd, mid - k * sd
    return pd.DataFrame({"bb_pctb": (close - lower) / (upper - lower), "bb_width": (upper - lower) / mid})


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's Average True Range."""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


# --------------------------------------------------------------------------- tables
def build_features(prices: pd.DataFrame, price_col: str = "Adj Close", technical: bool = False) -> pd.DataFrame:
    """Return features, the target return and the previous close, one row per tradable day."""
    close = prices[price_col]
    ret = close.pct_change()

    raw = pd.DataFrame(index=prices.index)  # values known at the close of each day
    for k in range(5):
        raw[f"ret_lag{k + 1}"] = ret.shift(k)
    raw["ret_mean5"] = ret.rolling(5).mean()
    raw["ret_mean20"] = ret.rolling(20).mean()
    raw["ret_std5"] = ret.rolling(5).std()
    raw["ret_std20"] = ret.rolling(20).std()
    raw["close_to_sma20"] = close / sma(close, 20) - 1
    raw["range_lag1"] = (prices["High"] - prices["Low"]) / prices["Close"]
    raw["volume_chg_lag1"] = np.log(prices["Volume"] / prices["Volume"].shift(1))

    if technical:
        # OHLC are unadjusted; rescale them by the adjustment factor so they match price_col.
        factor = close / prices["Close"]
        high, low = prices["High"] * factor, prices["Low"] * factor
        raw["close_to_sma50"] = close / sma(close, 50) - 1
        raw["sma5_to_sma20"] = sma(close, 5) / sma(close, 20) - 1
        raw["close_to_ema12"] = close / ema(close, 12) - 1
        raw[["macd", "macd_signal", "macd_hist"]] = macd(close).to_numpy()
        raw["rsi14"] = rsi(close, 14)
        bb = bollinger(close, 20)
        raw["bb_pctb20"], raw["bb_width20"] = bb["bb_pctb"], bb["bb_width"]
        raw["atr14_pct"] = atr(high, low, close, 14) / close
        raw["mom10"] = close / close.shift(10) - 1
        logv = np.log(prices["Volume"].replace(0, np.nan))
        raw["volume_z20"] = (logv - logv.rolling(20).mean()) / logv.rolling(20).std()

    out = raw.shift(1)  # row t only sees data up to the close of t-1
    out["prev_close"] = close.shift(1)
    out["target_ret"] = ret
    out["close"] = close
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def build_panel_features(panel: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    """Pooled feature table for all tickers with technical and market-wide features.

    Market features are the equal-weight average over tickers of information that is
    already lagged, so they also respect the t-1 rule.
    """
    tables = []
    for ticker, g in panel.groupby("Ticker", sort=True):
        t = build_features(g.set_index("Date"), price_col=price_col, technical=True)
        tables.append(t.assign(Ticker=ticker))
    df = pd.concat(tables).reset_index().rename(columns={"index": "Date"})
    by_date = df.groupby("Date")
    df["mkt_ret_lag1"] = by_date["ret_lag1"].transform("mean")
    df["mkt_ret_mean5"] = by_date["ret_mean5"].transform("mean")
    df["mkt_std20"] = by_date["ret_std20"].transform("mean")
    df["rel_ret_lag1"] = df["ret_lag1"] - df["mkt_ret_lag1"]
    df["abs_ret_lag1"] = df["ret_lag1"].abs()
    df["abs_ret_mean5"] = df[[f"ret_lag{k}" for k in range(1, 6)]].abs().mean(axis=1)
    df["target_up"] = (df["target_ret"] > 0).astype(int)
    df["target_absret"] = df["target_ret"].abs()
    return df.sort_values(["Date", "Ticker"]).reset_index(drop=True)
