# Data dictionary

## Raw price files (`data/raw/<TICKER>.csv`)

| Column | Type | Description |
|---|---|---|
| Date | date | US trading day |
| Open, High, Low, Close | float (USD) | Daily prices, split-adjusted by Yahoo, not dividend-adjusted |
| Adj Close | float (USD) | Close adjusted for splits and dividends. All returns use this column |
| Volume | integer | Shares traded |

## Feature table (`build_panel_features`)

One row per (Date, Ticker). A feature on row *t* uses data up to the close of *t − 1* only.

| Feature | Definition (computed at close of t−1) |
|---|---|
| ret_lag1 … ret_lag5 | Daily simple return 1–5 days before the target day |
| ret_mean5, ret_mean20 | Mean daily return over 5 / 20 days |
| ret_std5, ret_std20 | Standard deviation of daily returns over 5 / 20 days |
| close_to_sma20, close_to_sma50 | Adjusted close / simple moving average − 1 |
| sma5_to_sma20 | SMA5 / SMA20 − 1 |
| close_to_ema12 | Adjusted close / EMA12 − 1 |
| macd, macd_signal, macd_hist | (EMA12 − EMA26) / close, its 9-day EMA, and the difference |
| rsi14 | Wilder RSI, 14 days (0–100) |
| bb_pctb20, bb_width20 | Bollinger %b and band width (20 days, 2σ) |
| atr14_pct | Wilder ATR(14) / close, OHLC rescaled to adjusted prices |
| mom10 | 10-day price momentum |
| range_lag1 | (High − Low) / Close |
| volume_chg_lag1 | log(Volume / previous Volume) |
| volume_z20 | z-score of log volume vs. 20-day mean and std |
| abs_ret_lag1, abs_ret_mean5 | Absolute return of the last day / mean of the last 5 |
| mkt_ret_lag1, mkt_ret_mean5, mkt_std20 | Equal-weight averages across tickers of ret_lag1, ret_mean5, ret_std20 |
| rel_ret_lag1 | ret_lag1 − mkt_ret_lag1 |

## Targets

| Target | Definition | Task |
|---|---|---|
| target_ret | Adj close(t) / Adj close(t−1) − 1 | Regression |
| target_up | 1 if target_ret > 0 else 0 | Classification |
| target_absret | abs(target_ret), proxy for daily volatility | Regression |

## SQLite table `prices` (section 11, `sql/`)

`date TEXT (YYYY-MM-DD), ticker TEXT, open, high, low, close, adj_close REAL, volume INTEGER`, indexed on (ticker, date).
