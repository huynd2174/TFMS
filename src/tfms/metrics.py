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


# --------------------------------------------------------------------------- pooled (panel) metrics
def regression_metrics(pred: pd.DataFrame, col: str = "pred") -> dict:
    """Return-forecast metrics on the pooled out-of-sample predictions (returns in %)."""
    y, p = pred["target_ret"].to_numpy(), pred[col].to_numpy()
    return {
        "rows": int(len(pred)),
        "mae_pct": float(np.mean(np.abs(y - p)) * 100),
        "rmse_pct": float(np.sqrt(np.mean((y - p) ** 2)) * 100),
        "return_r2": r2(y, p),
        "direction_acc_pct": directional_accuracy(y, p) * 100,
    }


def panel_diebold_mariano(pred: pd.DataFrame, base: pd.DataFrame, col: str = "pred",
                          target: str = "target_ret") -> tuple[float, float]:
    """DM test on the per-date average squared-error differential (handles cross-ticker correlation).

    Negative statistic = ``pred`` has lower squared error than ``base``.
    """
    m = pred[["Date", "Ticker", target, col]].merge(
        base[["Date", "Ticker", col]], on=["Date", "Ticker"], suffixes=("", "_base")
    )
    m["d"] = (m[target] - m[col]) ** 2 - (m[target] - m[f"{col}_base"]) ** 2
    d = m.groupby("Date")["d"].mean().to_numpy()
    n = len(d)
    from scipy import stats

    var = np.var(d, ddof=0) / n
    stat = d.mean() / np.sqrt(var) * np.sqrt((n - 1) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def classification_metrics(pred: pd.DataFrame, col: str = "pred", threshold: float = 0.5,
                           base_rate: float | None = None) -> dict:
    """Direction metrics. ``pred[col]`` is P(up). Positive class = next-day close up.

    ``binomial_p_vs_coinflip`` tests accuracy > 50%. ``binomial_p_vs_train_majority`` tests accuracy >
    max(base_rate, 1 - base_rate), the hit rate a majority-class rule would have had in training.
    """
    from scipy import stats
    from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

    y = pred["target_up"].to_numpy()
    p = pred[col].to_numpy()
    yhat = (p >= threshold).astype(int)
    acc = accuracy_score(y, yhat)
    out = {
        "rows": int(len(y)),
        "accuracy_pct": acc * 100,
        "precision_up_pct": precision_score(y, yhat, zero_division=0) * 100,
        "recall_up_pct": recall_score(y, yhat, zero_division=0) * 100,
        "f1_up_pct": f1_score(y, yhat, zero_division=0) * 100,
        "f1_macro_pct": f1_score(y, yhat, average="macro", zero_division=0) * 100,
        "roc_auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
        "brier": brier_score_loss(y, np.clip(p, 0, 1)),
        "predicted_up_share_pct": float(yhat.mean() * 100),
    }
    hits = int((yhat == y).sum())
    out["binomial_p_vs_coinflip"] = float(stats.binomtest(hits, len(y), 0.5, alternative="greater").pvalue)
    if base_rate is not None:
        ref = max(base_rate, 1 - base_rate)
        out["binomial_p_vs_train_majority"] = float(stats.binomtest(hits, len(y), ref, alternative="greater").pvalue)
    return out
