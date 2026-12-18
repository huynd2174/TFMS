"""Walk-forward (expanding window) evaluation: train only on the past, predict the next block, repeat.

Two flavours:

* ``walk_forward_predict`` works on one ticker's feature table (rows = days).
* ``walk_forward_panel`` works on the pooled table (rows = ticker-days) and splits by
  *date*, so all tickers of a given day are always on the same side of the split.

``time_series_cv_score`` is used for hyperparameter selection. It only sees the
development period, never the final test period.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from .features import FEATURES


def walk_forward_splits(n_rows: int, initial_train: int, step: int):
    """Yield (train_idx, test_idx) with every training index strictly before every test index."""
    if initial_train <= 0 or step <= 0:
        raise ValueError("initial_train and step must be positive")
    start = initial_train
    while start < n_rows:
        end = min(start + step, n_rows)
        yield np.arange(0, start), np.arange(start, end)
        start = end


def walk_forward_predict(model, table: pd.DataFrame, test_start, step: int = 21) -> pd.DataFrame:
    """Predict every row from test_start on, refitting a fresh copy of the model every `step` rows."""
    initial_train = int(np.searchsorted(table.index, pd.Timestamp(test_start)))
    if initial_train < 100:
        raise ValueError("Need at least 100 training rows before test_start")
    X, y = table[FEATURES].to_numpy(), table["target_ret"].to_numpy()
    preds = np.full(len(table), np.nan)
    for train_idx, test_idx in walk_forward_splits(len(table), initial_train, step):
        fitted = deepcopy(model).fit(X[train_idx], y[train_idx])
        preds[test_idx] = fitted.predict(X[test_idx])
    out = table.iloc[initial_train:][["prev_close", "close", "target_ret"]].copy()
    out["pred_ret"] = preds[initial_train:]
    return out


def date_blocks(dates: pd.Series, test_start, step_days: int):
    """Split the unique trading dates from test_start on into consecutive blocks of step_days."""
    uniq = np.sort(pd.unique(dates))
    test_dates = uniq[uniq >= np.datetime64(pd.Timestamp(test_start))]
    return [test_dates[i:i + step_days] for i in range(0, len(test_dates), step_days)]


def _predict(model, X, task: str):
    if task == "classification":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def walk_forward_panel(model, df: pd.DataFrame, features, target: str, test_start,
                       step_days: int = 21, task: str = "regression", embargo_days: int = 0) -> pd.DataFrame:
    """Expanding-window walk-forward on the pooled table.

    For each block of ``step_days`` trading dates, a fresh copy of the model is fitted on
    all rows dated strictly before the block (minus an optional embargo) and predicts the block.
    Returns Date, Ticker, the target and ``pred`` (a return for regression, P(up) for classification).
    """
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    dates = df["Date"].to_numpy()
    uniq = np.sort(pd.unique(dates))
    out = []
    for block in date_blocks(df["Date"], test_start, step_days):
        first = block[0]
        pos = int(np.searchsorted(uniq, first))
        cutoff = uniq[max(pos - embargo_days, 0)]
        train = dates < cutoff
        test = np.isin(dates, block)
        if train.sum() < 200:
            raise ValueError("Need at least 200 training rows before test_start")
        fitted = deepcopy(model).fit(df.loc[train, features].to_numpy(), df.loc[train, target].to_numpy())
        part = df.loc[test, ["Date", "Ticker", "target_ret", target]].copy()
        part["pred"] = _predict(fitted, df.loc[test, features].to_numpy(), task)
        part["train_end"] = pd.Timestamp(df.loc[train, "Date"].max())
        out.append(part)
    res = pd.concat(out).reset_index(drop=True)
    return res.loc[:, ~res.columns.duplicated()]


def time_series_cv_score(model, df: pd.DataFrame, features, target: str, n_splits: int = 4,
                         task: str = "regression", min_train_dates: int = 120) -> float:
    """Mean validation score over expanding date-based folds (higher is better).

    Regression: negative MAE of the return. Classification: negative log loss.
    """
    from sklearn.metrics import log_loss, mean_absolute_error

    uniq = np.sort(pd.unique(df["Date"]))
    n = len(uniq)
    fold = (n - min_train_dates) // n_splits
    if fold < 10:
        raise ValueError("Development period too short for this many folds")
    scores = []
    for k in range(n_splits):
        lo = min_train_dates + k * fold
        hi = n if k == n_splits - 1 else lo + fold
        tr = df["Date"] < uniq[lo]
        va = (df["Date"] >= uniq[lo]) & (df["Date"] <= uniq[hi - 1])
        m = deepcopy(model).fit(df.loc[tr, features].to_numpy(), df.loc[tr, target].to_numpy())
        pred = _predict(m, df.loc[va, features].to_numpy(), task)
        y = df.loc[va, target].to_numpy()
        if task == "classification":
            scores.append(-log_loss(y, np.clip(pred, 1e-6, 1 - 1e-6), labels=[0, 1]))
        else:
            scores.append(-mean_absolute_error(y, pred))
    return float(np.mean(scores))


def tune(factory, grids: dict, df: pd.DataFrame, features, target: str, task: str, n_splits: int = 4) -> tuple[dict, pd.DataFrame]:
    """Grid search each model's small grid with time_series_cv_score. Returns best params and the full log."""
    best, log = {}, []
    for name, grid in grids.items():
        scored = []
        for params in grid:
            models = factory({name: params})
            if name not in models:
                break
            s = time_series_cv_score(models[name], df, features, target, n_splits, task)
            scored.append((s, params))
            log.append({"model": name, "params": str(params), "cv_score": s})
        if scored:
            best[name] = max(scored, key=lambda x: x[0])[1]
    return best, pd.DataFrame(log)
