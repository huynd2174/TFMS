"""GARCH(1,1) benchmark for the volatility forecast, written with numpy/scipy only.

GARCH is the textbook volatility model, so the HAR-style regression in the notebook is
compared with it. Returns are scaled to percent for numerical stability. The model is fitted
per ticker by Gaussian maximum likelihood on an expanding window and refitted at the same
dates as the other walk-forward models; each forecast uses returns up to the previous close only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import date_blocks

SQRT_2_OVER_PI = float(np.sqrt(2 / np.pi))


def garch_filter(r: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """Conditional variances sigma2[t] of r[t] given r[:t].

    sigma2[0] is the model's unconditional variance omega / (1 - alpha - beta), so no value
    depends on later returns. Returns an array of length len(r) + 1: the last value is the
    forecast for the next day.
    """
    r = np.asarray(r, float)
    s2 = np.empty(len(r) + 1)
    s2[0] = omega / max(1 - alpha - beta, 1e-4)
    for t in range(len(r)):
        s2[t + 1] = omega + alpha * r[t] ** 2 + beta * s2[t]
    return s2


def _neg_loglik(theta: np.ndarray, r: np.ndarray) -> float:
    omega, alpha, beta = theta
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
        return 1e12
    s2 = garch_filter(r, omega, alpha, beta)[:-1]
    return float(0.5 * np.sum(np.log(2 * np.pi * s2) + r ** 2 / s2))


def fit_garch11(r) -> dict:
    """Gaussian MLE of a zero-mean GARCH(1,1); returns omega, alpha, beta and persistence."""
    from scipy.optimize import minimize

    r = np.asarray(r, float)
    var = np.var(r)
    best = None
    for a0, b0 in [(0.05, 0.90), (0.10, 0.80), (0.15, 0.70)]:
        x0 = np.array([var * (1 - a0 - b0), a0, b0])
        res = minimize(_neg_loglik, x0, args=(r,), method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, beta = (float(v) for v in best.x)
    return {"omega": omega, "alpha": alpha, "beta": beta, "persistence": alpha + beta, "loglik": -float(best.fun)}


def garch_walk_forward(df: pd.DataFrame, test_start, step_days: int = 21) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-ticker GARCH(1,1) one-step forecasts of the next-day absolute return.

    ``df`` is the pooled feature table (Date, Ticker, target_ret, target_absret). For each block of
    ``step_days`` test dates the model is refitted on returns dated before the block, then the
    filter runs forward so the forecast for date d uses returns up to d - 1. The predicted absolute
    return is sigma * sqrt(2 / pi), the mean of |r| for a normal variable.
    """
    out, params = [], []
    for ticker, g in df.sort_values("Date").groupby("Ticker"):
        g = g.reset_index(drop=True)
        r_pct = g["target_ret"].to_numpy() * 100
        dates = g["Date"].to_numpy()
        for block in date_blocks(df["Date"], test_start, step_days):
            first = np.searchsorted(dates, block[0])
            last = np.searchsorted(dates, block[-1], side="right")
            if first < 200:
                raise ValueError("Need at least 200 training days before test_start")
            p = fit_garch11(r_pct[:first])
            s2 = garch_filter(r_pct[:last], p["omega"], p["alpha"], p["beta"])
            sigma = np.sqrt(s2[first:last]) / 100  # forecast for day t uses r[:t]
            part = g.loc[first:last - 1, ["Date", "Ticker", "target_ret", "target_absret"]].copy()
            part["pred"] = sigma * SQRT_2_OVER_PI
            part["train_end"] = pd.Timestamp(dates[first - 1])
            out.append(part)
            params.append({"ticker": ticker, "train_end": pd.Timestamp(dates[first - 1]).date(), **p})
    preds = pd.concat(out).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return preds, pd.DataFrame(params)
