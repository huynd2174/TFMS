"""The original TFMS pipeline (notebooks/legacy), kept as the base and corrected.

Original notebooks and what this module keeps or fixes:

* ``LSTM_.ipynb``: 2 x LSTM(50) + Dense(1), Adam, MSE, 100 epochs, batch 32, lookback 1,
  target ``Close``, chronological 80/20 split.
  Kept: architecture, optimiser, loss, epochs, batch size, lookback, target, split.
  Fixed: MinMaxScaler was fitted on the whole series (test data leaked into training);
  test sequences now continue from the last training day instead of dropping it;
  results are compared with the naive "tomorrow = today" forecast.
* ``RFR__.ipynb``: RandomForestRegressor + GridSearchCV over n_estimators {100, 200, 300}
  x min_samples_leaf {1, 5, 10}, features Open/High/Low/Close/Volume/date, target Adj Close.
  Kept: model, grid, feature columns, target.
  Fixed: features of the *same* day were used to predict that day's Adj Close and the split
  was random. Now the features are the previous day's values, the split is chronological
  (same 80/20 as the LSTM) and GridSearchCV uses TimeSeriesSplit. ``date_ordinal`` is
  dropped because a tree cannot use a date it has never seen.
* ``correlation_analysis.ipynb``: Pearson correlation between each method's single
  next-day prediction and the actual close, across 5 tickers (n = 5).
  Fixed: correlations are computed per ticker over the whole test period, on price levels
  (as in the original) and on returns, next to the naive forecast.
"""

from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd

ORIGINAL_RF_GRID = {"n_estimators": [100, 200, 300], "min_samples_leaf": [1, 5, 10]}
RF_FEATURES = ["Open", "High", "Low", "Close", "Volume"]


def chronological_split_index(n: int, train_split: float = 0.8) -> int:
    return int(n * train_split)


def price_forecast_metrics(actual, pred, prev) -> dict:
    """Metrics on price levels plus the direction implied by pred vs. the previous close."""
    actual, pred, prev = (np.asarray(v, float) for v in (actual, pred, prev))
    err = actual - pred
    true_move, pred_move = actual - prev, pred - prev
    mask = true_move != 0
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(np.mean(np.abs(err) / actual) * 100),
        "r2_price": float(1 - np.sum(err ** 2) / np.sum((actual - actual.mean()) ** 2)),
        "corr_price": float(np.corrcoef(actual, pred)[0, 1]),
        "corr_return": float(np.corrcoef(true_move / prev, pred_move / prev)[0, 1]) if np.std(pred_move) > 0 else 0.0,
        "direction_acc_pct": float(np.mean((true_move[mask] > 0) == (pred_move[mask] > 0)) * 100),
    }


# --------------------------------------------------------------------------- LSTM (original LSTM_.ipynb)
def make_lstm_sequences(prices: np.ndarray, train_split: float = 0.8, lookback: int = 1):
    """Scaler fitted on the training part only; test windows may start inside the training part.

    Returns X_train, y_train, X_test, y_test (scaled), the scaler and the test-target indices.
    """
    from sklearn.preprocessing import MinMaxScaler

    prices = np.asarray(prices, float).reshape(-1, 1)
    split = chronological_split_index(len(prices), train_split)
    scaler = MinMaxScaler(feature_range=(0, 1)).fit(prices[:split])  # fix: train only
    scaled = scaler.transform(prices)
    X, y, idx = [], [], []
    for t in range(lookback, len(scaled)):
        X.append(scaled[t - lookback:t, 0])
        y.append(scaled[t, 0])
        idx.append(t)
    X, y, idx = np.array(X), np.array(y), np.array(idx)
    train = idx < split
    X = X.reshape(len(X), lookback, 1)
    return X[train], y[train], X[~train], y[~train], scaler, idx[~train]


def create_lstm_model(input_shape):
    """Same architecture as the original notebook."""
    from keras.layers import LSTM, Dense, Input
    from keras.models import Sequential

    model = Sequential([Input(shape=input_shape), LSTM(50, return_sequences=True), LSTM(50), Dense(1)])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def set_seeds(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras

        keras.utils.set_random_seed(seed)
    except Exception:  # pragma: no cover
        pass


def run_original_lstm(prices: pd.DataFrame, column: str = "Close", train_split: float = 0.8, lookback: int = 1,
                      epochs: int = 100, batch_size: int = 32, seed: int = 42) -> pd.DataFrame:
    """Train the original LSTM on one ticker and return test-period predictions with the naive forecast."""
    set_seeds(seed)
    values = prices[column].to_numpy()
    X_tr, y_tr, X_te, y_te, scaler, idx = make_lstm_sequences(values, train_split, lookback)
    model = create_lstm_model((lookback, 1))
    model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, verbose=0, shuffle=True)
    pred = scaler.inverse_transform(model.predict(X_te, verbose=0)).ravel()
    return pd.DataFrame({"actual": values[idx], "pred": pred, "prev": values[idx - 1]}, index=prices.index[idx])


# --------------------------------------------------------------------------- Random Forest (original RFR__.ipynb)
def rf_tables(prices: pd.DataFrame) -> pd.DataFrame:
    """Previous-day OHLCV as features, next-day Adj Close and return as targets."""
    df = prices[RF_FEATURES].shift(1).add_suffix("_prev")
    df["prev_adj_close"] = prices["Adj Close"].shift(1)
    df["target_adj_close"] = prices["Adj Close"]
    df["target_ret"] = prices["Adj Close"] / prices["Adj Close"].shift(1) - 1
    return df.dropna()


def run_original_rf(prices: pd.DataFrame, target: str = "price", train_split: float = 0.8, seed: int = 42,
                    grid: dict | None = None, cv_splits: int = 5) -> tuple[pd.DataFrame, dict]:
    """Original Random Forest + GridSearchCV, with lagged features, a time split and TimeSeriesSplit CV.

    target="price" keeps the original target (Adj Close). target="return" predicts the next-day
    return with the same model and grid, and converts it back to a price for comparison.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

    t = rf_tables(prices)
    feats = [f"{c}_prev" for c in RF_FEATURES]
    split = chronological_split_index(len(t), train_split)
    tr, te = t.iloc[:split], t.iloc[split:]
    y_col = "target_adj_close" if target == "price" else "target_ret"
    gs = GridSearchCV(RandomForestRegressor(random_state=seed, n_jobs=-1), grid or ORIGINAL_RF_GRID,
                      cv=TimeSeriesSplit(n_splits=cv_splits), scoring="neg_mean_squared_error")
    gs.fit(tr[feats], tr[y_col])
    raw = gs.predict(te[feats])
    pred = raw if target == "price" else te["prev_adj_close"].to_numpy() * (1 + raw)
    out = pd.DataFrame({"actual": te["target_adj_close"], "pred": pred, "prev": te["prev_adj_close"]})
    return out, gs.best_params_


def naive_forecast(prices: pd.DataFrame, column: str, train_split: float = 0.8, lookback: int = 1) -> pd.DataFrame:
    """Tomorrow = today, on exactly the LSTM's test days."""
    values = prices[column].to_numpy()
    split = chronological_split_index(len(values), train_split)
    idx = np.arange(max(split, lookback), len(values))
    return pd.DataFrame({"actual": values[idx], "pred": values[idx - 1], "prev": values[idx - 1]},
                        index=prices.index[idx])
