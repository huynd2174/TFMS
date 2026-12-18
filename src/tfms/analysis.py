"""Descriptive financial statistics used in the exploratory part of the notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns of a Date x Ticker price matrix (first row dropped)."""
    return prices.pct_change(fill_method=None).iloc[1:]


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).iloc[1:]


def cumulative_returns(returns: pd.DataFrame) -> pd.DataFrame:
    return (1 + returns.fillna(0)).cumprod() - 1


def drawdowns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices / prices.cummax() - 1


def risk_return_table(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised return/volatility, Sharpe (rf = 0), drawdown and shape of the distribution."""
    from scipy import stats

    rows = {}
    for col in returns:
        r = returns[col].dropna()
        equity = (1 + r).cumprod()
        jb = stats.jarque_bera(r)
        rows[col] = {
            "start": r.index.min().date(),
            "days": len(r),
            "total_return_pct": (equity.iloc[-1] - 1) * 100,
            "ann_return_pct": (equity.iloc[-1] ** (TRADING_DAYS / len(r)) - 1) * 100,
            "ann_vol_pct": r.std() * np.sqrt(TRADING_DAYS) * 100,
            "sharpe": r.mean() / r.std() * np.sqrt(TRADING_DAYS),
            "max_drawdown_pct": (equity / equity.cummax() - 1).min() * 100,
            "worst_day_pct": r.min() * 100,
            "best_day_pct": r.max() * 100,
            "skew": stats.skew(r),
            "excess_kurtosis": stats.kurtosis(r),
            "jarque_bera_p": jb.pvalue,
        }
    return pd.DataFrame(rows).T


def stationarity_and_autocorrelation(prices: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
    """ADF on log price and on returns; Ljung-Box on returns and on squared returns.

    Expected for liquid stocks: prices non-stationary, returns stationary, little linear
    autocorrelation in returns, strong autocorrelation in squared returns (volatility clustering).
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller

    rows = {}
    for col in prices:
        p = prices[col].dropna()
        r = np.log(p).diff().dropna()
        rows[col] = {
            "adf_p_log_price": adfuller(np.log(p), autolag="AIC")[1],
            "adf_p_returns": adfuller(r, autolag="AIC")[1],
            f"ljungbox_p_returns_lag{lags}": float(acorr_ljungbox(r, lags=[lags])["lb_pvalue"].iloc[0]),
            f"ljungbox_p_sq_returns_lag{lags}": float(acorr_ljungbox(r ** 2, lags=[lags])["lb_pvalue"].iloc[0]),
            "lag1_autocorr_returns": r.autocorr(1),
            "lag1_autocorr_abs_returns": r.abs().autocorr(1),
        }
    return pd.DataFrame(rows).T


def volatility_regimes(returns: pd.Series, window: int = 21, labels=("Low vol", "Mid vol", "High vol")) -> pd.Series:
    """Label each day by the tercile of its trailing realised volatility (descriptive only, not a feature)."""
    vol = returns.rolling(window).std() * np.sqrt(TRADING_DAYS)
    return pd.qcut(vol, 3, labels=list(labels))


def monthly_returns(prices: pd.Series) -> pd.DataFrame:
    """Year x Month table of monthly returns in % for a price series."""
    m = prices.resample("ME").last().pct_change(fill_method=None).dropna() * 100
    return m.groupby([m.index.year, m.index.month]).first().unstack()
