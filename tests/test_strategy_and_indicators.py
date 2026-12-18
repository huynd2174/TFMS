import numpy as np
import pandas as pd
import pytest

from tfms.strategy import (
    drawdown_series,
    max_drawdown,
    weighted_returns,
    long_flat_returns,
    portfolio_returns,
    compare_strategies,
)
from tfms.features import sma, ema, macd


def test_drawdown_series_hand_example():
    returns = pd.Series([0.10, -0.50, 0.20])
    dd = drawdown_series(returns)
    assert np.allclose(dd.to_numpy(), np.array([0.0, -0.5, -0.4]))
    assert dd.min() == pytest.approx(max_drawdown(returns))


def test_weighted_returns_clips_and_charges_turnover():
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    df = pd.DataFrame(
        {
            "Date": dates,
            "Ticker": ["A", "A", "A"],
            "target_ret": [0.01, 0.02, 0.03],
            "weight": [1.5, 0.5, -0.2],
        }
    )
    res = weighted_returns(df, "weight", cost_bps=10.0)
    expected_position = np.array([1.0, 0.5, 0.0])
    expected_turnover = np.array([1.0, 0.5, 0.5])
    expected_net = (
        expected_position * np.array([0.01, 0.02, 0.03])
        - expected_turnover * 0.001
    )
    assert np.allclose(res["position"].to_numpy(), expected_position)
    assert np.allclose(res["turnover"].to_numpy(), expected_turnover)
    assert np.allclose(res["net_ret"].to_numpy(), expected_net)


def test_turnover_resets_per_ticker():
    d1 = pd.Timestamp("2020-01-01")
    d2 = pd.Timestamp("2020-01-02")
    df = pd.DataFrame(
        {
            "Date": [d1, d2, d1, d2],
            "Ticker": ["A", "A", "B", "B"],
            "target_ret": [0.01, 0.02, 0.03, 0.04],
            "signal": [1.0, 1.0, 1.0, 1.0],
        }
    )
    df = df.iloc[[2, 0, 3, 1]].reset_index(drop=True)
    res = long_flat_returns(df, "signal", threshold=0.0, cost_bps=10.0)
    res = res.sort_values(["Ticker", "Date"])
    for ticker in ["A", "B"]:
        turnovers = res.loc[res["Ticker"] == ticker, "turnover"].to_numpy()
        assert np.allclose(turnovers, np.array([1.0, 0.0]))


def test_portfolio_returns_equal_weight():
    d1 = pd.Timestamp("2020-01-01")
    d2 = pd.Timestamp("2020-01-02")
    df = pd.DataFrame(
        {
            "Date": [d1, d1, d2, d2],
            "Ticker": ["A", "B", "A", "B"],
            "net_ret": [0.02, 0.00, 0.01, 0.03],
        }
    )
    res = portfolio_returns(df)
    expected = pd.Series([0.01, 0.02], index=pd.Index([d1, d2]))
    assert res.index.equals(expected.index)
    assert np.allclose(res.to_numpy(), expected.to_numpy())


def test_compare_strategies_buy_and_hold_and_always():
    dates = pd.to_datetime(
        ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
    )
    rows = []
    a_returns = [0.01, 0.02, 0.03, 0.04]
    b_returns = [0.03, 0.04, 0.05, 0.06]
    for i, d in enumerate(dates):
        rows.append(
            {"Date": d, "Ticker": "A", "target_ret": a_returns[i], "signal": 1.0}
        )
        rows.append(
            {"Date": d, "Ticker": "B", "target_ret": b_returns[i], "signal": 1.0}
        )
    pred = pd.DataFrame(rows)
    summary, daily = compare_strategies({"always": (pred, "signal", 0.0)}, cost_bps=10.0)
    assert "buy_and_hold_equal_weight" in summary.index
    assert "always" in summary.index
    daily = daily.sort_index()
    expected_bh = pd.Series([0.019, 0.03, 0.04, 0.05], index=pd.Index(dates))
    assert np.allclose(
        daily["buy_and_hold_equal_weight"].to_numpy(), expected_bh.to_numpy()
    )
    assert np.allclose(
        daily["always"].to_numpy(),
        daily["buy_and_hold_equal_weight"].to_numpy(),
    )
    assert summary.loc["always", "exposure_pct"] == pytest.approx(100.0)


def test_sma_ema_basic():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    sma_vals = sma(s, 3)
    expected_sma = np.array([np.nan, np.nan, 2.0, 3.0, 4.0])
    assert np.allclose(sma_vals.to_numpy(), expected_sma, equal_nan=True)
    ema_vals = ema(s, 3)
    assert np.isnan(ema_vals.iloc[0])
    assert np.isnan(ema_vals.iloc[1])
    expected_third = s.ewm(span=3, adjust=False).mean().iloc[2]
    assert ema_vals.iloc[2] == pytest.approx(expected_third)
    const = pd.Series([7.0] * 30)
    ema_const = ema(const, 3)
    non_nan = ema_const.dropna()
    assert len(non_nan) > 0
    assert np.allclose(non_nan.to_numpy(), 7.0)


def test_macd_zero_on_constant_price():
    close = pd.Series([100.0] * 60)
    df = macd(close)
    assert list(df.columns) == ["macd", "macd_signal", "macd_hist"]
    for col in df.columns:
        vals = df[col].dropna()
        assert np.allclose(vals.to_numpy(), 0.0)
    close_inc = pd.Series(np.arange(100.0, 160.0))
    df_inc = macd(close_inc)
    assert df_inc["macd"].iloc[-1] > 0
