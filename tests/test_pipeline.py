import numpy as np
import pandas as pd
import pytest

from tfms.backtest import walk_forward_predict, walk_forward_splits
from tfms.data import TICKERS, load_prices
from tfms.features import FEATURES, build_features
from tfms.metrics import directional_accuracy, evaluate, r2
from tfms.models import NaiveLastClose, make_models
from tfms.sentiment import label, score_headlines


@pytest.fixture(scope="module")
def aapl():
    return load_prices("AAPL")


def test_all_tickers_load_sorted_and_unique():
    for t in TICKERS:
        df = load_prices(t)
        assert df.index.is_monotonic_increasing
        assert df.index.is_unique
        assert len(df) > 700


def test_features_do_not_see_the_future(aapl):
    """Changing prices from day t onward must not change any feature on day t."""
    base = build_features(aapl)
    cut = base.index[300]
    shocked = aapl.copy()
    shocked.loc[shocked.index >= cut, ["Open", "High", "Low", "Close", "Adj Close"]] *= 3
    shocked.loc[shocked.index >= cut, "Volume"] *= 5
    after = build_features(shocked)
    pd.testing.assert_frame_equal(base.loc[:cut, FEATURES], after.loc[:cut, FEATURES])
    # but the target on day t does change
    assert base.loc[cut, "target_ret"] != after.loc[cut, "target_ret"]


def test_target_matches_prices(aapl):
    t = build_features(aapl)
    np.testing.assert_allclose(t["prev_close"] * (1 + t["target_ret"]), t["close"])


def test_walk_forward_splits_are_strictly_chronological():
    seen = []
    for tr, te in walk_forward_splits(100, 40, 15):
        assert tr.max() < te.min()
        assert tr.min() == 0
        seen.extend(te)
    assert seen == list(range(40, 100))


def test_naive_model_reproduces_yesterdays_close(aapl):
    table = build_features(aapl)
    pred = walk_forward_predict(NaiveLastClose(), table, "2022-01-03")
    m = evaluate(pred)
    assert pred.index.min() >= pd.Timestamp("2022-01-03")
    assert m["return_r2"] <= 0.0
    assert m["long_flat_return_pct"] == 0.0


def test_all_models_run_and_predict_finite_values(aapl):
    table = build_features(aapl).iloc[:400]
    for name, model in make_models().items():
        pred = walk_forward_predict(model, table, table.index[300], step=50)
        assert np.isfinite(pred["pred_ret"]).all(), name


def test_metrics():
    assert r2([1, 2, 3], [1, 2, 3]) == 1.0
    assert directional_accuracy([0.1, -0.1, 0.0], [0.2, 0.3, 1.0]) == 0.5


def test_sentiment_labels_without_network():
    df = score_headlines(["good", "bad", "meh", ""], scorer={"good": 0.5, "bad": -0.4, "meh": 0.0}.get)
    assert list(df["sentiment"]) == ["positive", "negative", "neutral"]
    assert label(0.05) == "neutral"


def test_diebold_mariano_detects_a_clearly_better_model():
    from tfms.metrics import diebold_mariano

    rng = np.random.default_rng(0)
    good, bad = rng.normal(0, 1, 500), rng.normal(0, 2, 500)
    stat, p = diebold_mariano(good, bad)
    assert stat < 0 and p < 0.001
    stat, p = diebold_mariano(good, good + 1e-9 * rng.normal(size=500))
    assert p > 0.05


def test_binomial_direction_test():
    from tfms.metrics import direction_binomial_p

    t = np.array([1.0] * 100)
    assert direction_binomial_p(t, t) < 1e-10
    assert direction_binomial_p(t, -t) == 1.0
