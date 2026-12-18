"""Research backtest of simple long/flat rules built on out-of-sample predictions.

Assumptions (stated again in the notebook and README):

* The signal for day t is formed from information up to the close of day t-1 and the position
  is held from the close of t-1 to the close of t (close-to-close, no intraday execution).
* Transaction cost is charged on every change of position, ``cost_bps`` per unit traded.
* No shorting, no leverage, no slippage model beyond the flat cost, no taxes, risk-free rate = 0.
* The portfolio gives each ticker an equal 1/N sleeve and is rebalanced daily.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the compounded equity curve, as a negative fraction."""
    equity = (1 + returns.fillna(0)).cumprod()
    return float((equity / equity.cummax() - 1).min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    equity = (1 + returns.fillna(0)).cumprod()
    return equity / equity.cummax() - 1


def performance(returns: pd.Series, position: pd.Series | None = None) -> dict:
    """Summary statistics for a daily return series."""
    r = returns.dropna()
    n = len(r)
    total = float((1 + r).prod() - 1)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if n > 1 else float("nan")
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if n > 1 and r.std(ddof=1) > 0 else float("nan")
    out = {
        "days": n,
        "total_return_pct": total * 100,
        "cagr_pct": ((1 + total) ** (TRADING_DAYS / n) - 1) * 100 if n else float("nan"),
        "ann_vol_pct": ann_vol * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": max_drawdown(r) * 100,
    }
    if position is not None:
        p = position.reindex(r.index).fillna(0)
        out["exposure_pct"] = float((p > 0).mean() * 100)
        out["trades"] = int(p.diff().abs().fillna(p.abs()).gt(0).sum())
    return out


def long_flat_returns(pred: pd.DataFrame, signal_col: str, threshold: float, cost_bps: float = 10.0) -> pd.DataFrame:
    """Per ticker-day position (1 if signal > threshold else 0) and net strategy return.

    ``pred`` needs Date, Ticker, target_ret and ``signal_col``.
    """
    df = pred.sort_values(["Ticker", "Date"]).copy()
    df["position"] = (df[signal_col] > threshold).astype(float)
    prev = df.groupby("Ticker")["position"].shift(1).fillna(0.0)
    df["turnover"] = (df["position"] - prev).abs()
    df["gross_ret"] = df["position"] * df["target_ret"]
    df["net_ret"] = df["gross_ret"] - df["turnover"] * cost_bps / 10_000
    return df


def weighted_returns(pred: pd.DataFrame, weight_col: str, cost_bps: float = 10.0) -> pd.DataFrame:
    """Like long_flat_returns but with a continuous weight in [0, 1] taken from ``weight_col``."""
    df = pred.sort_values(["Ticker", "Date"]).copy()
    df["position"] = df[weight_col].clip(0, 1).astype(float)
    prev = df.groupby("Ticker")["position"].shift(1).fillna(0.0)
    df["turnover"] = (df["position"] - prev).abs()
    df["gross_ret"] = df["position"] * df["target_ret"]
    df["net_ret"] = df["gross_ret"] - df["turnover"] * cost_bps / 10_000
    return df


def vol_target_weights(pred_absret: pd.Series, target_ann_vol: float = 0.20) -> pd.Series:
    """Weight = target vol / forecast vol, capped at 1 (no leverage).

    For a zero-mean normal return, E|r| = sigma * sqrt(2 / pi), so sigma is estimated as
    the forecast absolute return times sqrt(pi / 2).
    """
    sigma = pred_absret.clip(lower=1e-6) * np.sqrt(np.pi / 2)
    return (target_ann_vol / np.sqrt(TRADING_DAYS) / sigma).clip(upper=1.0)


def rolling_vol_weights(trailing_std: pd.Series, target_ann_vol: float = 0.20) -> pd.Series:
    """Classic volatility targeting with no model: weight = target vol / trailing realised vol, capped at 1.

    ``trailing_std`` must only use returns up to the previous close (the ``ret_std20`` feature does).
    """
    return (target_ann_vol / np.sqrt(TRADING_DAYS) / trailing_std.clip(lower=1e-6)).clip(upper=1.0)


def portfolio_returns(df: pd.DataFrame, col: str = "net_ret") -> pd.Series:
    """Equal-weight average over tickers for each date."""
    return df.groupby("Date")[col].mean().sort_index()


def compare_strategies(pred_by_name: dict, cost_bps: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pred_by_name maps a strategy name to (prediction frame, signal column, threshold).

    Adds an equal-weight buy-and-hold benchmark. Returns (summary table, daily portfolio returns).
    """
    daily, rows = {}, []
    first = next(iter(pred_by_name.values()))[0]
    bh = first[["Date", "Ticker", "target_ret"]].copy()
    bh["net_ret"] = bh["target_ret"]
    bh_port = portfolio_returns(bh)
    # buy-and-hold pays one entry cost on day one
    bh_port.iloc[0] -= cost_bps / 10_000
    daily["buy_and_hold_equal_weight"] = bh_port
    rows.append({"strategy": "buy_and_hold_equal_weight", **performance(bh_port)})
    for name, (pred, col, thr) in pred_by_name.items():
        # thr=None means ``col`` already holds a weight in [0, 1]
        pos = weighted_returns(pred, col, cost_bps) if thr is None else long_flat_returns(pred, col, thr, cost_bps)
        port = portfolio_returns(pos)
        exposure = pos.groupby("Date")["position"].mean()
        daily[name] = port
        perf = performance(port)
        perf["exposure_pct"] = float(exposure.mean() * 100)
        perf["turnover_per_day"] = float(pos.groupby("Date")["turnover"].mean().mean())
        rows.append({"strategy": name, **perf})
    return pd.DataFrame(rows).set_index("strategy"), pd.DataFrame(daily)


def block_bootstrap_difference(ret_a: pd.Series, ret_b: pd.Series, block: int = 10, n_boot: int = 2000,
                               seed: int = 42) -> pd.DataFrame:
    """Circular block bootstrap of paired daily returns: how uncertain is "A minus B"?

    Days are resampled in blocks of ``block`` consecutive days (keeping volatility clustering), the
    same blocks for both strategies so their correlation is kept. Returns, for total return, annual
    volatility, Sharpe ratio and maximum drawdown: the observed difference A - B, a 95% interval and
    the share of resamples in which A - B > 0.
    """
    both = pd.concat([ret_a, ret_b], axis=1).dropna().to_numpy()
    n = len(both)
    rng = np.random.default_rng(seed)

    def stats(x):
        tot = np.prod(1 + x, axis=0) - 1
        sd = x.std(axis=0, ddof=1)
        eq = np.cumprod(1 + x, axis=0)
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0)
        return {"total_return_pct": tot * 100, "ann_vol_pct": sd * np.sqrt(TRADING_DAYS) * 100,
                "sharpe": x.mean(axis=0) / sd * np.sqrt(TRADING_DAYS), "max_drawdown_pct": mdd * 100}

    observed = {k: v[0] - v[1] for k, v in stats(both).items()}
    n_blocks = int(np.ceil(n / block))
    draws = {k: [] for k in observed}
    for _ in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        for k, v in stats(both[idx]).items():
            draws[k].append(v[0] - v[1])
    rows = []
    for k, obs in observed.items():
        d = np.asarray(draws[k])
        rows.append({"metric": k, "observed_diff": obs, "ci95_low": np.percentile(d, 2.5),
                     "ci95_high": np.percentile(d, 97.5), "share_positive": float((d > 0).mean())})
    return pd.DataFrame(rows).set_index("metric")
