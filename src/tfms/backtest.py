"""Walk-forward (expanding window) backtest: train only on the past, predict the next block, repeat."""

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
