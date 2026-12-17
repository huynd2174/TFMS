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


# =========================================================================== step-by-step replays
# The functions below replay every step of the original notebooks (same order, same printed
# quantities, same charts) in two settings: "original" = the code as published, leaks included,
# and "fixed" = the same steps with only the leaks removed. The notebook prints them side by side.

# Numbers printed in the original notebooks (notebooks/legacy), kept as a record for comparison.
ORIGINAL_REPORTED = {
    "rf_aapl_next_day_pred": 150.89,
    "lstm_goog": {"train_mae": 1.5225, "train_mse": 4.2292, "train_rmse": 2.0565, "train_r2": 0.9950,
                  "test_mae": 1.9538, "test_mse": 7.1086, "test_rmse": 2.6662, "test_r2": 0.9279,
                  "X_train_shape": (625, 1, 1), "X_test_shape": (155, 1, 1), "next_day_pred": 99.83},
}
# correlation_analysis.ipynb: one "tomorrow" forecast per method and ticker, typed in by hand.
ORIGINAL_CORRELATION_TABLE = pd.DataFrame({
    "Company": ["AAPL", "AMZN", "GOOG", "MSFT", "TSLA"],
    "RFR": [150.89, 97.64, 94.83, 262.78, 196.80],
    "LSTM": [152.20, 100.84, 99.98, 266.33, 200.68],
    "SA": [0.081, 0.093, 0.163, 0.091, 0.135],
    "Actual Close": [153.85, 99.54, 95.00, 271.32, 194.64],
})


def _reg_metrics(y, p) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mse = float(mean_squared_error(y, p))
    return {"MAE": float(mean_absolute_error(y, p)), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y, p))}


def rf_step_by_step(raw: pd.DataFrame, setting: str = "original", seed: int = 42, grid: dict | None = None,
                    cv: int = 5) -> dict:
    """Replay RFR__.ipynb step by step.

    ``raw`` is the CSV as read by ``pd.read_csv`` (Date, Open, High, Low, Close, Adj Close, Volume).
    setting="original": same-day features incl. ``date_ordinal``, random 80/20 split, GridSearchCV(cv=5),
    KFold cross_val_score, "tomorrow" = last row copied with date + 1, exactly as published.
    setting="fixed": the same steps with yesterday's Open/High/Low/Close/Volume as features, a
    chronological 80/20 split, TimeSeriesSplit for the grid search and the CV, and the next-day
    forecast made from the last available day's values for the next business day.
    """
    from datetime import timedelta

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score, train_test_split

    if setting not in {"original", "fixed"}:
        raise ValueError("setting must be 'original' or 'fixed'")
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    out = {"setting": setting, "data_head": df.head(), "n_rows": len(df), "n_missing": int(df.isna().sum().sum()),
           "dtypes": df.dtypes.astype(str)}
    df["date_ordinal"] = df["Date"].map(pd.Timestamp.toordinal)
    if setting == "original":
        X = df.drop(["Adj Close", "Date"], axis=1)
        y = df["Adj Close"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        splitter = cv
    else:
        feats = df[RF_FEATURES].shift(1).add_suffix("_prev")
        keep = feats.notna().all(axis=1)
        X, y, dates = feats[keep], df.loc[keep, "Adj Close"], df.loc[keep, "Date"]
        split = chronological_split_index(len(X))
        X_train, X_test, y_train, y_test = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
        out["test_period"] = (dates.iloc[split].date(), dates.iloc[-1].date())
        splitter = TimeSeriesSplit(n_splits=cv)
    out.update(features=list(X.columns), X_head=X.head(), train_shape=X_train.shape, test_shape=X_test.shape,
               train_describe=X_train.describe())

    gs = GridSearchCV(RandomForestRegressor(random_state=seed), grid or ORIGINAL_RF_GRID, cv=splitter,
                      scoring="neg_mean_squared_error")
    gs.fit(X_train, y_train)
    res = pd.DataFrame(gs.cv_results_)
    out["grid_table"] = (res[["param_n_estimators", "param_min_samples_leaf", "mean_test_score", "rank_test_score"]]
                         .assign(mean_cv_mse=lambda d: -d["mean_test_score"]).drop(columns="mean_test_score")
                         .sort_values("rank_test_score").reset_index(drop=True))
    out["best_params"] = gs.best_params_

    imputer = SimpleImputer(strategy="mean")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    model = RandomForestRegressor(**gs.best_params_, random_state=seed).fit(X_train_imp, y_train)
    y_pred = model.predict(X_test_imp)
    out.update(y_test=y_test.to_numpy(), y_pred=y_pred, test_metrics=_reg_metrics(y_test, y_pred),
               residuals=y_test.to_numpy() - y_pred)
    out["cv_fold_r2"] = cross_val_score(model, X_train_imp, y_train, cv=splitter, scoring="r2")
    y_train_pred = model.predict(X_train_imp)
    out["train_vs_test"] = pd.DataFrame({"R2": [_reg_metrics(y_train, y_train_pred)["R2"], out["test_metrics"]["R2"]],
                                         "MSE": [_reg_metrics(y_train, y_train_pred)["MSE"], out["test_metrics"]["MSE"]]},
                                        index=["train", "test"])

    tuned = RandomForestRegressor(min_samples_leaf=10, random_state=seed).fit(X_train_imp, y_train)
    y_pred_tuned = tuned.predict(X_test_imp)
    out.update(y_pred_tuned=y_pred_tuned, tuned_metrics=_reg_metrics(y_test, y_pred_tuned))

    last_date = df["Date"].max()
    if setting == "original":
        # as published: copy the last row, change only the date, predict that row's Adj Close
        nxt = df.iloc[-1:].copy()
        nxt["Date"] = last_date + timedelta(days=1)
        nxt["date_ordinal"] = nxt["Date"].iloc[0].toordinal()
        x_next = nxt.drop(["Adj Close", "Date"], axis=1)
        out["next_day_date"] = (last_date + timedelta(days=1)).date()
    else:
        # fixed: today's values are a legitimate input for the next trading day
        x_next = df[RF_FEATURES].iloc[-1:].add_suffix("_prev")
        out["next_day_date"] = (last_date + pd.offsets.BDay(1)).date()
    out["next_day_pred"] = float(model.predict(imputer.transform(x_next))[0])
    out["next_day_pred_tuned"] = float(tuned.predict(imputer.transform(x_next))[0])
    out["last_adj_close"] = float(df["Adj Close"].iloc[-1])
    if setting == "fixed":
        prev_adj = df.loc[keep, "Adj Close"].shift(1).to_numpy()[split:]
        out["naive_test_metrics"] = _reg_metrics(y_test, prev_adj)
    return out


def original_prepare_stock_data(df_: pd.DataFrame, target_column: str = "Close", train_split: float = 0.8,
                                lookback: int = 1):
    """LSTM_.ipynb's prepare_stock_data, unchanged (scaler fitted on the whole series, sequences
    built separately inside train and test, which drops the first test day and one day at each end)."""
    from sklearn.preprocessing import MinMaxScaler

    prices = df_[target_column].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices)
    train_size = int(len(scaled_prices) * train_split)
    train_data, test_data = scaled_prices[0:train_size], scaled_prices[train_size:len(scaled_prices)]

    def create_sequences(data, lookback):
        X, y = [], []
        for i in range(len(data) - lookback - 1):
            X.append(data[i:(i + lookback), 0])
            y.append(data[i + lookback, 0])
        return np.array(X), np.array(y)

    X_train, y_train = create_sequences(train_data, lookback)
    X_test, y_test = create_sequences(test_data, lookback)
    X_train = np.reshape(X_train, (X_train.shape[0], lookback, 1))
    X_test = np.reshape(X_test, (X_test.shape[0], lookback, 1))
    test_idx = train_size + lookback + np.arange(len(y_test))
    return X_train, y_train, X_test, y_test, scaler, test_idx


def lstm_step_by_step(raw: pd.DataFrame, setting: str = "original", column: str = "Close", epochs: int = 100,
                      batch_size: int = 32, seed: int = 42) -> dict:
    """Replay LSTM_.ipynb step by step (shapes, training history, scaled-scale R² scatter,
    predictions before and after inverse scaling, train/test MAE/MSE/RMSE/R², next-day forecast,
    model summary). setting="fixed" only swaps the data preparation for ``make_lstm_sequences``."""
    if setting not in {"original", "fixed"}:
        raise ValueError("setting must be 'original' or 'fixed'")
    from sklearn.metrics import r2_score

    set_seeds(seed)
    values = raw[column].to_numpy(dtype=float)
    if setting == "original":
        X_train, y_train, X_test, y_test, scaler, test_idx = original_prepare_stock_data(raw, column, 0.8, 1)
    else:
        X_train, y_train, X_test, y_test, scaler, test_idx = make_lstm_sequences(values, 0.8, 1)
    model = create_lstm_model((X_train.shape[1], 1))
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    train_predict = model.predict(X_train, verbose=0)
    test_predict = model.predict(X_test, verbose=0)
    inv = lambda a: scaler.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()
    lines = []
    model.summary(print_fn=lambda s, **k: lines.append(s))
    dates = pd.to_datetime(raw["Date"])
    if setting == "original":
        # as published: model.predict(X_test[-1:]); the sequence builder dropped the last days, so the
        # input is two trading days before the end of the data
        x_last, input_pos = X_test[-1:], int(test_idx[-1] - 1)
    else:
        # fixed: the last available price is the input for the next trading day
        x_last, input_pos = scaler.transform(values[-1:].reshape(-1, 1)).reshape(1, 1, 1), len(values) - 1
    tomorrow_scaled = float(model.predict(x_last, verbose=0)[0][0])
    out = {
        "setting": setting, "X_train_shape": X_train.shape, "X_test_shape": X_test.shape,
        "loss_history": history.history["loss"],
        "r2_scaled": float(r2_score(y_test, test_predict)),
        "y_test_scaled": y_test, "test_pred_scaled": test_predict.ravel(),
        "train_pred_scaled_head": train_predict[:5].ravel(), "test_pred_scaled_head": test_predict[:5].ravel(),
        "train_pred_head": inv(train_predict[:5]), "test_pred_head": inv(test_predict[:5]),
        "y_test": inv(y_test), "test_pred": inv(test_predict), "test_dates": pd.to_datetime(raw["Date"]).iloc[test_idx].to_numpy(),
        "train_metrics": _reg_metrics(inv(y_train), inv(train_predict)),
        "test_metrics": _reg_metrics(inv(y_test), inv(test_predict)),
        "next_day_scaled": tomorrow_scaled, "next_day_pred": float(inv([tomorrow_scaled])[0]),
        "next_day_input_date": dates.iloc[input_pos].date(),
        "model_summary": "\n".join(lines),
    }
    prev = values[test_idx - 1]
    out["naive_test_metrics"] = _reg_metrics(values[test_idx], prev)
    out["test_mape_pct"] = float(np.mean(np.abs(out["y_test"] - out["test_pred"]) / out["y_test"]) * 100)
    out["naive_mape_pct"] = float(np.mean(np.abs(values[test_idx] - prev) / values[test_idx]) * 100)
    return out


def original_correlations(table: pd.DataFrame = ORIGINAL_CORRELATION_TABLE) -> pd.Series:
    """correlation_analysis.ipynb: Pearson correlation of each method with the actual close (n = 5)."""
    return pd.Series({m: float(table[m].corr(table["Actual Close"])) for m in ["RFR", "LSTM", "SA"]})


def sentiment_summary(df: pd.DataFrame) -> dict:
    """SA_.ipynb's tables: label counts, mean score, headlines sorted by score, stats per label."""
    return {
        "counts": df["sentiment"].value_counts(),
        "average_score": float(df["score"].mean()),
        "sorted": df.sort_values(by="score", ascending=False),
        "summary_stats": df.groupby("sentiment").agg({"score": ["count", "mean", "min", "max"]}).round(3),
    }
