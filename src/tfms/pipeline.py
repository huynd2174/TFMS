"""End-to-end experiment runners shared by the notebook and scripts/run_pipeline.py.

Protocol (the same for every task):

1. Development period = all dates before ``test_start``. Small hyperparameter grids are
   compared with expanding, date-based TimeSeriesSplit folds inside this period only.
2. Final test period = ``test_start`` onward. Models are refitted every ``step_days`` trading
   days on all data available before each block (expanding window) and predict that block.
3. The test period is never used to choose features, models, hyperparameters or thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .backtest import tune, walk_forward_panel
from .features import ALL_FEATURES, VOL_FEATURES
from .garch import garch_walk_forward
from .metrics import classification_metrics, panel_diebold_mariano, r2, regression_metrics
from .models import PARAM_GRIDS, HistoricalMean, make_classifiers, make_regressors
from .strategy import compare_strategies, rolling_vol_weights, vol_target_weights


@dataclass
class Config:
    test_start: str = "2022-01-03"
    step_days: int = 21          # refit roughly once a month
    cost_bps: float = 10.0       # per unit of position change
    target_ann_vol: float = 0.20
    cv_splits: int = 4
    seed: int = 42
    fast: bool = False           # fewer trees, quarterly refits, no tuning: pipeline smoke test

    def effective_step(self) -> int:
        return 63 if self.fast else self.step_days

    def as_dict(self) -> dict:
        return asdict(self)


def _direction_features() -> list[str]:
    # PreviousDirection reads column 0, so ret_lag1 goes first.
    return ["ret_lag1"] + [f for f in ALL_FEATURES if f != "ret_lag1"]


def run_return_regression(df: pd.DataFrame, cfg: Config):
    dev = df[df["Date"] < cfg.test_start]
    if cfg.fast:
        best, log = {}, pd.DataFrame()
    else:
        best, log = tune(lambda p: make_regressors(p, cfg.seed), PARAM_GRIDS["regression"], dev,
                         ALL_FEATURES, "target_ret", "regression", cfg.cv_splits)
    preds = {
        name: walk_forward_panel(m, df, ALL_FEATURES, "target_ret", cfg.test_start, cfg.effective_step(), "regression")
        for name, m in make_regressors(best, cfg.seed, cfg.fast).items()
    }
    rows = []
    for name, p in preds.items():
        row = {"model": name, **regression_metrics(p)}
        if name != "naive_zero_return":
            row["dm_stat_vs_naive"], row["dm_p_vs_naive"] = panel_diebold_mariano(p, preds["naive_zero_return"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), preds, best, log


def run_direction_classification(df: pd.DataFrame, cfg: Config):
    feats = _direction_features()
    dev = df[df["Date"] < cfg.test_start]
    if cfg.fast:
        best, log = {}, pd.DataFrame()
    else:
        best, log = tune(lambda p: make_classifiers(p, cfg.seed), PARAM_GRIDS["classification"], dev,
                         feats, "target_up", "classification", cfg.cv_splits)
    base_rate = float(dev["target_up"].mean())
    preds = {
        name: walk_forward_panel(m, df, feats, "target_up", cfg.test_start, cfg.effective_step(), "classification")
        for name, m in make_classifiers(best, cfg.seed, cfg.fast).items()
    }
    rows = [{"model": n, **classification_metrics(p, base_rate=base_rate)} for n, p in preds.items()]
    return pd.DataFrame(rows).set_index("model"), preds, best, log, base_rate


class ScaledColumn:
    """Rolling-volatility benchmark: predicts k * X[:, col], with k fitted on the training window."""

    def __init__(self, col: int = 0):
        self.col = col

    def fit(self, X, y):
        self.k_ = float(np.mean(y) / np.mean(np.asarray(X)[:, self.col]))
        return self

    def predict(self, X):
        return np.asarray(X)[:, self.col] * self.k_


def volatility_models(cfg: Config) -> dict:
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {
        "train_mean_absret": (HistoricalMean(), VOL_FEATURES),
        "rolling_20d_volatility": (ScaledColumn(VOL_FEATURES.index("ret_std20")), VOL_FEATURES),
        "har_linear": (make_pipeline(StandardScaler(), LinearRegression()), VOL_FEATURES),
    }
    try:
        import lightgbm as lgb

        models["lightgbm_all_features"] = (
            lgb.LGBMRegressor(n_estimators=100 if cfg.fast else 300, learning_rate=0.01, num_leaves=4,
                              min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=cfg.seed, verbose=-1, n_jobs=4),
            ALL_FEATURES,
        )
    except Exception as exc:  # pragma: no cover
        print(f"[volatility] lightgbm not available ({exc.__class__.__name__}); skipping it.")
    return models


def run_volatility_forecast(df: pd.DataFrame, cfg: Config):
    """Forecast next-day absolute return, a noisy but unbiased proxy of daily volatility."""
    preds = {}
    for name, (model, feats) in volatility_models(cfg).items():
        preds[name] = walk_forward_panel(model, df, feats, "target_absret", cfg.test_start, cfg.effective_step(),
                                         "regression")
    # textbook benchmark: per-ticker GARCH(1,1), refitted at the same dates
    preds["garch_1_1"], _ = garch_walk_forward(df, cfg.test_start, cfg.effective_step())
    rows = []
    for name, p in preds.items():
        y, e = p["target_absret"].to_numpy(), p["target_absret"].to_numpy() - p["pred"].to_numpy()
        rows.append({
            "model": name,
            "rows": len(p),
            "mae_pct": float(np.mean(np.abs(e)) * 100),
            "rmse_pct": float(np.sqrt(np.mean(e ** 2)) * 100),
            "r2": r2(y, p["pred"]),
            "corr": float(np.corrcoef(y, p["pred"])[0, 1]) if p["pred"].std() > 0 else 0.0,
        })
    out = pd.DataFrame(rows).set_index("model")
    for name, p in preds.items():
        if name != "train_mean_absret":
            out.loc[name, "dm_stat_vs_train_mean"], out.loc[name, "dm_p_vs_train_mean"] = panel_diebold_mariano(
                p, preds["train_mean_absret"], target="target_absret")
        if name not in {"train_mean_absret", "garch_1_1"}:
            out.loc[name, "dm_stat_vs_garch"], out.loc[name, "dm_p_vs_garch"] = panel_diebold_mariano(
                p, preds["garch_1_1"], target="target_absret")
    return out, preds


VOL_TARGET_WINDOWS = [("2021 (bull market)", "2021-01-01", "2021-12-31"),
                      ("2022 - Feb 2023 (bear market)", "2022-01-01", "2023-12-31"),
                      ("Whole period 2021 - Feb 2023", "2021-01-01", "2023-12-31")]


def run_vol_targeting_windows(df: pd.DataFrame, cfg: Config, start: str = "2021-01-04", windows=None):
    """Volatility targeting in more than one market regime.

    The HAR-style volatility model is re-run walk-forward from ``start`` (training only on earlier
    dates), then two volatility-targeting rules are compared with equal-weight buy-and-hold in each
    window: one sized by the HAR forecast, one by the trailing 20-day volatility (no model).
    Returns (summary table, daily returns over the whole period).
    """
    model, feats = volatility_models(cfg)["har_linear"]
    p = walk_forward_panel(model, df, feats, "target_absret", start, cfg.effective_step(), "regression")
    idx = pd.MultiIndex.from_frame(p[["Date", "Ticker"]])
    p["w_har"] = vol_target_weights(p["pred"], cfg.target_ann_vol).to_numpy()
    p["w_roll20"] = rolling_vol_weights(df.set_index(["Date", "Ticker"])["ret_std20"].reindex(idx),
                                        cfg.target_ann_vol).to_numpy()
    rows, daily = [], None
    for label, lo, hi in windows or VOL_TARGET_WINDOWS:
        q = p[(p["Date"] >= lo) & (p["Date"] <= hi)]
        tb, d = compare_strategies({"vol_target_har_forecast": (q, "w_har", None),
                                    "vol_target_rolling_20d": (q, "w_roll20", None)}, cfg.cost_bps)
        tb = tb.reset_index().assign(window=label, start=q["Date"].min().date(), end=q["Date"].max().date())
        rows.append(tb)
        if daily is None or len(d) > len(daily):
            daily = d
    cols = ["window", "start", "end", "strategy", "total_return_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct",
            "exposure_pct", "turnover_per_day"]
    return pd.concat(rows)[cols].reset_index(drop=True), daily


def permutation_importance_panel(model, df: pd.DataFrame, features, target: str, test_start, task: str,
                                 n_repeats: int = 5, seed: int = 42) -> pd.DataFrame:
    """Fit once on the development period, then measure how much the test score drops when each
    feature is shuffled. Used only to *explain* a model, never to select one."""
    from copy import deepcopy

    from sklearn.inspection import permutation_importance

    dev, test = df[df["Date"] < test_start], df[df["Date"] >= test_start]
    m = deepcopy(model).fit(dev[features].to_numpy(), dev[target].to_numpy())
    from sklearn.metrics import get_scorer

    scoring = "neg_log_loss" if task == "classification" else "neg_mean_squared_error"
    X_te, y_te = test[features].to_numpy(), test[target].to_numpy()
    base_error = -get_scorer(scoring)(m, X_te, y_te)
    res = permutation_importance(m, X_te, y_te, scoring=scoring, n_repeats=n_repeats, random_state=seed, n_jobs=1)
    # express as % increase of the test error when the feature is shuffled
    return (pd.DataFrame({"feature": features,
                          "importance_pct": res.importances_mean / base_error * 100,
                          "importance_std_pct": res.importances_std / base_error * 100})
            .sort_values("importance_pct", ascending=False).reset_index(drop=True))
