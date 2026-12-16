"""The original models are kept; these tests pin down the fixes applied to them."""

import numpy as np
import pandas as pd
import pytest

from tfms.data import load_prices
from tfms.original import (ORIGINAL_RF_GRID, make_lstm_sequences, naive_forecast, price_forecast_metrics,
                           rf_tables, run_original_rf)
from tfms.sentiment import original_label, score_headlines


@pytest.fixture(scope="module")
def goog():
    return load_prices("GOOG")


def test_lstm_scaler_is_fitted_on_training_data_only(goog):
    values = goog["Close"].to_numpy()
    X_tr, y_tr, X_te, y_te, scaler, idx = make_lstm_sequences(values, 0.8, lookback=1)
    split = int(len(values) * 0.8)
    assert scaler.data_max_[0] == pytest.approx(values[:split].max())
    assert scaler.data_min_[0] == pytest.approx(values[:split].min())
    # every test target is after the split, the first one is exactly the split day, none is dropped
    assert idx[0] == split and idx[-1] == len(values) - 1 and len(idx) == len(values) - split
    # the input of each test row is the previous day's (scaled) price
    np.testing.assert_allclose(scaler.inverse_transform(X_te[:, -1, :]).ravel(), values[idx - 1])
    assert len(X_tr) + len(X_te) == len(values) - 1


def test_lstm_and_naive_share_the_same_test_days(goog):
    n = naive_forecast(goog, "Close")
    _, _, _, _, _, idx = make_lstm_sequences(goog["Close"].to_numpy())
    assert list(n.index) == list(goog.index[idx])


def test_rf_features_are_previous_day(goog):
    t = rf_tables(goog)
    day = t.index[10]
    prev_day = goog.index[goog.index.get_loc(day) - 1]
    assert t.loc[day, "Close_prev"] == goog.loc[prev_day, "Close"]
    assert t.loc[day, "target_adj_close"] == goog.loc[day, "Adj Close"]


def test_original_rf_runs_with_original_grid_keys(goog):
    assert ORIGINAL_RF_GRID == {"n_estimators": [100, 200, 300], "min_samples_leaf": [1, 5, 10]}
    out, best = run_original_rf(goog.iloc[:300], "return", grid={"n_estimators": [20], "min_samples_leaf": [5]}, cv_splits=3)
    assert set(best) == {"n_estimators", "min_samples_leaf"}
    assert out.index.min() > goog.index[200]  # chronological split, test is the last 20%


def test_price_metrics_naive_has_zero_change_correlation():
    a = np.array([10.0, 11, 10.5, 12])
    prev = np.array([9.5, 10, 11, 10.5])
    m = price_forecast_metrics(a, prev, prev)
    assert m["corr_return"] == 0.0 and m["mae"] == pytest.approx(np.mean(np.abs(a - prev)))


def test_original_sentiment_rule():
    assert [original_label(v) for v in (0.01, 0.0, -0.2)] == ["positive", "neutral", "negative"]
    df = score_headlines(["a", "b"], scorer={"a": 0.01, "b": 0.0}.get, labeller=original_label)
    assert list(df["sentiment"]) == ["positive", "neutral"]


def test_notebook_trains_lstm_with_several_seeds_and_tests_against_naive():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import notebook_cells

    code = "\n".join(src for kind, src in notebook_cells.CELLS if kind == "code")
    assert "LSTM_SEEDS = [SEED] if FAST else [SEED, 7, 2024]" in code
    assert "dm_p_vs_naive" in code and "block_bootstrap_difference" in code
