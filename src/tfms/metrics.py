"""Price and return metrics for next-day forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def r2(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def directional_accuracy(ret_true, ret_pred) -> float:
    """Share of days where the predicted sign matches the actual sign. Days with a 0% move are skipped.

    A prediction of exactly 0 counts as "down", so a model that always predicts 0 is not rewarded.
    """
    ret_true, ret_pred = np.asarray(ret_true, float), np.asarray(ret_pred, float)
    mask = ret_true != 0
    return float(np.mean((ret_true[mask] > 0) == (ret_pred[mask] > 0)))


def evaluate(pred: pd.DataFrame) -> dict:
    """pred needs columns prev_close, close, target_ret and pred_ret."""
    price_pred = pred["prev_close"] * (1 + pred["pred_ret"])
    err = pred["close"] - price_pred
    long_flat = np.where(pred["pred_ret"] > 0, pred["target_ret"], 0.0)
    return {
        "days": int(len(pred)),
        "price_mae": float(err.abs().mean()),
        "price_rmse": float(np.sqrt((err ** 2).mean())),
        "price_mape_pct": float((err.abs() / pred["close"]).mean() * 100),
        "price_r2": r2(pred["close"], price_pred),
        "return_r2": r2(pred["target_ret"], pred["pred_ret"]),
        "direction_acc_pct": directional_accuracy(pred["target_ret"], pred["pred_ret"]) * 100,
        "long_flat_return_pct": float((np.prod(1 + long_flat) - 1) * 100),
        "buy_hold_return_pct": float((np.prod(1 + pred["target_ret"]) - 1) * 100),
    }


def diebold_mariano(err_model, err_base, h: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test on squared errors. Negative stat means the model beats the baseline.

    Returns (statistic, two-sided p-value). Uses the Harvey et al. (1997) small-sample correction.
    """
    from scipy import stats

    d = np.asarray(err_model, float) ** 2 - np.asarray(err_base, float) ** 2
    n = len(d)
    d_mean = d.mean()
    gamma = [np.sum((d[k:] - d_mean) * (d[: n - k] - d_mean)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = d_mean / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(dm), df=n - 1)
    return float(dm), float(p)


def direction_binomial_p(ret_true, ret_pred, p0: float = 0.5) -> float:
    """One-sided binomial test: is directional accuracy greater than p0 (coin flip)?"""
    from scipy import stats

    ret_true, ret_pred = np.asarray(ret_true, float), np.asarray(ret_pred, float)
    mask = ret_true != 0
    hits = int(np.sum((ret_true[mask] > 0) == (ret_pred[mask] > 0)))
    return float(stats.binomtest(hits, int(mask.sum()), p0, alternative="greater").pvalue)
