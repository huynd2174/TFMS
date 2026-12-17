"""Tests for indicators, the pooled panel pipeline, the strategy backtest, SQL and sentiment alignment."""

import numpy as np
import pandas as pd
import pytest

from tfms.analysis import daily_returns, drawdowns, risk_return_table
from tfms.backtest import date_blocks, time_series_cv_score, walk_forward_panel
from tfms.data import TICKERS, find_data_dir, load_panel, quality_report, wide
from tfms.features import ALL_FEATURES, atr, bollinger, build_panel_features, rsi
from tfms.metrics import classification_metrics, panel_diebold_mariano, regression_metrics
from tfms.models import HistoricalMean, MajorityClass, NaiveLastClose, PreviousDirection
from tfms.sentiment import align_news_to_trading_days, daily_sentiment_features
from tfms.sql import connect, run_file
from tfms.strategy import long_flat_returns, max_drawdown, performance, vol_target_weights


@pytest.fixture(scope="module")
def panel():
    return load_panel()


@pytest.fixture(scope="module")
def feat(panel):
    return build_panel_features(panel)


# ---------------------------------------------------------------- data
def test_data_dir_and_quality(panel):
    d = find_data_dir()
    raw = pd.read_csv(d / "AAPL.csv")
    q = quality_report(raw)
    assert q["missing_values"] == 0 and q["duplicate_dates"] == 0 and q["ohlc_inconsistent_rows"] == 0
    assert set(panel["Ticker"]) == set(TICKERS)
    assert not panel.duplicated(["Date", "Ticker"]).any()


def test_data_dir_env_override(tmp_path, monkeypatch):
    (tmp_path / "AAPL.csv").write_text("Date,Open,High,Low,Close,Adj Close,Volume\n")
    monkeypatch.setenv("TFMS_DATA_DIR", str(tmp_path))
    assert find_data_dir() == tmp_path


# ---------------------------------------------------------------- indicators
def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert rsi(up, 14).dropna().eq(100).all()
    rng = np.random.default_rng(1)
    noisy = pd.Series(100 + rng.normal(0, 1, 500).cumsum())
    r = rsi(noisy, 14).dropna()
    assert r.between(0, 100).all() and 30 < r.mean() < 70


def test_rsi_matches_hand_computed_wilder():
    close = pd.Series([44.0, 44.5, 44.0, 45.0, 46.0])
    # gains: .5,0,1,1 losses: 0,.5,0,0 ; n=2 Wilder smoothing alpha=1/2, seeded at first value
    out = rsi(close, 2)
    gain = pd.Series([0.5, 0.0, 1.0, 1.0]).ewm(alpha=0.5, adjust=False).mean().iloc[-1]
    loss = pd.Series([0.0, 0.5, 0.0, 0.0]).ewm(alpha=0.5, adjust=False).mean().iloc[-1]
    assert out.iloc[-1] == pytest.approx(100 - 100 / (1 + gain / loss))


def test_bollinger_and_atr():
    c = pd.Series(np.linspace(10, 20, 40))
    b = bollinger(c, 20).dropna()
    assert (b["bb_width"] > 0).all()
    flat = pd.Series([10.0] * 30)
    a = atr(flat + 1, flat - 1, flat, 14).dropna()
    np.testing.assert_allclose(a, 2.0)


def test_panel_features_do_not_see_the_future(panel):
    base = build_panel_features(panel)
    cut = pd.Timestamp("2021-06-01")
    shocked = panel.copy()
    m = shocked["Date"] >= cut
    shocked.loc[m, ["Open", "High", "Low", "Close", "Adj Close"]] *= 2.5
    shocked.loc[m, "Volume"] *= 4
    after = build_panel_features(shocked)
    a = base[base.Date <= cut].set_index(["Date", "Ticker"])[ALL_FEATURES]
    b = after[after.Date <= cut].set_index(["Date", "Ticker"])[ALL_FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_panel_targets(feat):
    assert feat[ALL_FEATURES].notna().all().all()
    assert ((feat["target_ret"] > 0).astype(int) == feat["target_up"]).all()
    np.testing.assert_allclose(feat["target_absret"], feat["target_ret"].abs())


# ---------------------------------------------------------------- walk-forward
def test_walk_forward_panel_trains_only_on_the_past(feat):
    small = feat[feat.Date < "2021-09-01"]
    pred = walk_forward_panel(HistoricalMean(), small, ALL_FEATURES, "target_ret", "2021-06-01", step_days=21)
    assert (pred["train_end"] < pred["Date"]).all()
    assert pred["Date"].min() >= pd.Timestamp("2021-06-01")
    n_test = (small.Date >= "2021-06-01").sum()
    assert len(pred) == n_test


def test_date_blocks_cover_all_test_dates(feat):
    blocks = date_blocks(feat["Date"], "2022-01-03", 21)
    dates = np.concatenate(blocks)
    assert len(dates) == len(np.unique(dates)) == feat.loc[feat.Date >= "2022-01-03", "Date"].nunique()


def test_cv_score_uses_development_data_only(feat):
    dev = feat[feat.Date < "2022-01-03"]
    s = time_series_cv_score(NaiveLastClose(), dev, ALL_FEATURES, "target_ret", n_splits=3)
    assert s < 0
    s2 = time_series_cv_score(MajorityClass(), dev, ALL_FEATURES, "target_up", n_splits=3, task="classification")
    assert -0.75 < s2 < -0.6


def test_baseline_classifiers():
    X = np.array([[0.01], [-0.02], [0.0]])
    assert PreviousDirection().fit(X, None).predict(X).tolist() == [1, 0, 0]
    m = MajorityClass().fit(X, np.array([1, 1, 0]))
    assert m.predict(X).tolist() == [1, 1, 1]


# ---------------------------------------------------------------- metrics
def test_classification_and_regression_metrics():
    df = pd.DataFrame({"target_up": [1, 0, 1, 0], "target_ret": [0.01, -0.01, 0.02, -0.02], "pred": [0.9, 0.1, 0.8, 0.2]})
    m = classification_metrics(df, base_rate=0.5)
    assert m["accuracy_pct"] == 100 and m["roc_auc"] == 1.0
    r = regression_metrics(df.assign(pred=df["target_ret"]))
    assert r["mae_pct"] == 0 and r["direction_acc_pct"] == 100


def test_panel_dm_sign():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2022-01-01", periods=300)
    y = rng.normal(0, 1, 300)
    good = pd.DataFrame({"Date": dates, "Ticker": "A", "target_ret": y, "pred": y + rng.normal(0, 0.1, 300)})
    bad = good.assign(pred=y + rng.normal(0, 1, 300))
    stat, p = panel_diebold_mariano(good, bad)
    assert stat < 0 and p < 0.001


# ---------------------------------------------------------------- strategy
def test_strategy_accounting_and_costs():
    pred = pd.DataFrame({"Date": pd.date_range("2022-01-03", periods=4), "Ticker": "A",
                         "target_ret": [0.01, -0.02, 0.03, 0.01], "signal": [1, 0, 1, 1]})
    out = long_flat_returns(pred, "signal", 0.5, cost_bps=10)
    # in on day 1 (cost), out day 2 (cost), in day 3 (cost), hold day 4
    np.testing.assert_allclose(out["net_ret"], [0.01 - 0.001, -0.001, 0.03 - 0.001, 0.01])
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    perf = performance(pd.Series([0.01] * 252))
    assert perf["total_return_pct"] == pytest.approx((1.01 ** 252 - 1) * 100)


def test_vol_target_weights_cap_and_scale():
    w = vol_target_weights(pd.Series([0.001, 0.05]), target_ann_vol=0.2)
    assert w.iloc[0] == 1.0 and 0 < w.iloc[1] < 0.25


# ---------------------------------------------------------------- analysis + SQL
def test_risk_return_table_matches_manual(panel):
    rets = daily_returns(wide(panel))
    rr = risk_return_table(rets)
    a = rets["AAPL"].dropna()
    assert rr.loc["AAPL", "total_return_pct"] == pytest.approx(((1 + a).prod() - 1) * 100)


def test_sql_queries_match_pandas(panel):
    con = connect(panel)
    prices = wide(panel)
    d = run_file(con, "01_daily_returns.sql")
    d = d[d.ticker == "GOOG"].dropna()
    np.testing.assert_allclose(d["daily_return"].to_numpy(), daily_returns(prices)["GOOG"].dropna().to_numpy())
    ma = run_file(con, "03_moving_averages_drawdown.sql")
    ma = ma[ma.ticker == "AMZN"]
    np.testing.assert_allclose(ma["drawdown"].to_numpy(), drawdowns(prices)["AMZN"].to_numpy())
    np.testing.assert_allclose(ma["ma50"].dropna().to_numpy(), prices["AMZN"].rolling(50).mean().dropna().to_numpy())
    mon = run_file(con, "02_monthly_performance.sql")
    m_pd = prices["MSFT"].resample("ME").last().pct_change().dropna()
    m_sql = mon[mon.ticker == "MSFT"].sort_values("month")["mom_return"].to_numpy()
    np.testing.assert_allclose(m_sql, m_pd.to_numpy())
    for f in ["04_yearly_summary.sql", "05_volume_spikes.sql", "06_running_total_and_streaks.sql"]:
        assert len(run_file(con, f)) > 0


# ---------------------------------------------------------------- sentiment alignment
def test_news_alignment_respects_market_close():
    days = pd.bdate_range("2022-02-28", "2022-03-11")
    news = pd.DataFrame({
        "published_at": ["2022-03-01T15:59:00-05:00", "2022-03-01T16:00:00-05:00", "2022-03-05T09:00:00-05:00",
                         "2022-03-01T22:00:00Z"],
        "ticker": "AAPL", "score": [0.5, -0.5, 0.2, 0.1]})
    out = align_news_to_trading_days(news, days)
    assert out["usable_for"].dt.strftime("%Y-%m-%d").tolist() == ["2022-03-02", "2022-03-03", "2022-03-08", "2022-03-03"]
    agg = daily_sentiment_features(out)
    assert agg.loc[agg.Date == "2022-03-03", "sent_count"].item() == 2


def test_garch_recovers_parameters_and_uses_past_only():
    import numpy as np
    import pandas as pd

    from tfms.garch import fit_garch11, garch_filter, garch_walk_forward

    rng = np.random.default_rng(0)
    n, omega, alpha, beta = 3000, 0.05, 0.08, 0.90
    r, s2 = np.empty(n), omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    p = fit_garch11(r)
    assert abs(p["alpha"] - alpha) < 0.04 and abs(p["beta"] - beta) < 0.05
    # the forecast for day t must not change when day t's return changes
    s_a = garch_filter(r[:100], p["omega"], p["alpha"], p["beta"])
    r2 = r[:100].copy(); r2[50] = 25.0
    s_b = garch_filter(r2, p["omega"], p["alpha"], p["beta"])
    assert np.allclose(s_a[:51], s_b[:51]) and not np.isclose(s_a[51], s_b[51])
    dates = pd.bdate_range("2020-01-01", periods=400)
    df = pd.DataFrame({"Date": dates, "Ticker": "X", "target_ret": r[:400] / 100})
    df["target_absret"] = df["target_ret"].abs()
    preds, params = garch_walk_forward(df, dates[300], step_days=50)
    assert len(preds) == 100 and (preds["train_end"] < preds["Date"]).all() and len(params) == 2


def test_block_bootstrap_difference_is_centred_on_observed():
    import numpy as np
    import pandas as pd

    from tfms.strategy import block_bootstrap_difference

    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0.001, 0.01, 300))
    out = block_bootstrap_difference(a, a * 0.5, block=10, n_boot=300)
    assert set(out.index) == {"total_return_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct"}
    row = out.loc["ann_vol_pct"]
    assert row["ci95_low"] <= row["observed_diff"] <= row["ci95_high"] and row["share_positive"] == 1.0
    same = block_bootstrap_difference(a, a, n_boot=50)
    assert np.allclose(same["observed_diff"], 0)


def test_rolling_vol_weights_are_capped_and_inverse_to_vol():
    import numpy as np
    import pandas as pd

    from tfms.strategy import rolling_vol_weights

    w = rolling_vol_weights(pd.Series([0.001, 0.0126, 0.03, 0.0]), 0.20)
    assert w.iloc[0] == 1.0 and w.iloc[3] == 1.0          # low vol and zero vol: capped, no leverage
    assert np.isclose(w.iloc[1], 0.20 / np.sqrt(252) / 0.0126)
    assert w.iloc[2] < w.iloc[1] < 1.0


def test_vol_targeting_windows_use_only_earlier_training_data():
    import sys
    from pathlib import Path

    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tfms.data import find_data_dir, load_panel
    from tfms.features import build_panel_features
    from tfms.pipeline import Config, run_vol_targeting_windows

    feat = build_panel_features(load_panel(["AAPL", "MSFT"], find_data_dir()))
    tab, daily = run_vol_targeting_windows(feat, Config(fast=True))
    assert set(tab["strategy"]) == {"buy_and_hold_equal_weight", "vol_target_har_forecast", "vol_target_rolling_20d"}
    assert tab["window"].nunique() == 3 and daily.index.min() >= pd.Timestamp("2021-01-04")
    assert (tab.loc[tab["strategy"] != "buy_and_hold_equal_weight", "exposure_pct"] <= 100).all()


def test_dashboard_reads_saved_metrics(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path

    import pytest

    if importlib.util.find_spec("plotly") is None:
        pytest.skip("plotly not installed")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from tfms.dashboard import build_dashboard

    out = build_dashboard(root / "reports" / "metrics", root / "data" / "raw", tmp_path / "d.html")
    html = out.read_text()
    assert html.count("plotly-graph-div") == 5 and "Volatility targeting by market regime" in html
    assert "/home/" not in html
