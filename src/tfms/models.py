"""Forecasters. Every model has fit(X, y) and predict(X); classifiers also have predict_proba(X).

XGBoost and LightGBM are optional: they are pre-installed on Kaggle, and the
pipeline skips them with a message if they are missing locally.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class NaiveLastClose:
    """Predicts a 0% return, i.e. tomorrow's price equals today's close (random walk)."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class HistoricalMean:
    """Predicts the average daily return seen in the training window (random walk with drift)."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class MajorityClass:
    """Always predicts the most frequent class of the training window, with its frequency as probability."""

    def fit(self, X, y):
        self.p_up_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p_up_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class PreviousDirection:
    """Predicts that tomorrow moves in the same direction as today (momentum of one day).

    Needs the lag-1 return as the first column of X.
    """

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = (np.asarray(X)[:, 0] > 0).astype(float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)


def _optional(name: str):
    try:
        if name == "xgboost":
            import xgboost

            return xgboost
        if name == "lightgbm":
            import lightgbm

            return lightgbm
    except Exception as exc:  # pragma: no cover - depends on the environment
        print(f"[models] {name} not available ({exc.__class__.__name__}); skipping it.")
    return None


def make_models(random_state: int = 42) -> dict:
    """Per-ticker return regressors used by scripts/run_backtest.py."""
    return {
        "naive_last_close": NaiveLastClose(),
        "historical_mean": HistoricalMean(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=10, max_features=0.5,
            n_jobs=-1, random_state=random_state,
        ),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_depth=3, l2_regularization=1.0,
            random_state=random_state,
        ),
    }


def make_regressors(params: dict | None = None, random_state: int = 42, fast: bool = False) -> dict:
    """Pooled next-day return regressors. ``params`` overrides defaults per model name."""
    params = params or {}
    n_trees = 100 if fast else 300
    models = {
        "naive_zero_return": NaiveLastClose(),
        "historical_mean": HistoricalMean(),
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), Ridge(**{"alpha": 100.0, **params.get("ridge", {})})),
        "random_forest": RandomForestRegressor(
            **{"n_estimators": n_trees, "min_samples_leaf": 50, "max_features": 0.3,
               "n_jobs": -1, "random_state": random_state, **params.get("random_forest", {})}
        ),
    }
    xgb = _optional("xgboost")
    if xgb is not None:
        models["xgboost"] = xgb.XGBRegressor(
            **{"n_estimators": n_trees, "learning_rate": 0.02, "max_depth": 3, "subsample": 0.8,
               "colsample_bytree": 0.8, "reg_lambda": 5.0, "n_jobs": 4, "random_state": random_state,
               "verbosity": 0, **params.get("xgboost", {})}
        )
    lgb = _optional("lightgbm")
    if lgb is not None:
        models["lightgbm"] = lgb.LGBMRegressor(
            **{"n_estimators": n_trees, "learning_rate": 0.02, "num_leaves": 8, "min_child_samples": 100,
               "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 5.0,
               "random_state": random_state, "verbose": -1, "n_jobs": 4, **params.get("lightgbm", {})}
        )
    return models


def make_classifiers(params: dict | None = None, random_state: int = 42, fast: bool = False) -> dict:
    """Pooled next-day direction classifiers (1 = close up)."""
    params = params or {}
    n_trees = 100 if fast else 300
    models = {
        "majority_class": MajorityClass(),
        "previous_direction": PreviousDirection(),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(**{"C": 0.1, "max_iter": 2000, **params.get("logistic_regression", {})}),
        ),
        "random_forest": RandomForestClassifier(
            **{"n_estimators": n_trees, "min_samples_leaf": 50, "max_features": 0.3,
               "n_jobs": -1, "random_state": random_state, **params.get("random_forest", {})}
        ),
    }
    xgb = _optional("xgboost")
    if xgb is not None:
        models["xgboost"] = xgb.XGBClassifier(
            **{"n_estimators": n_trees, "learning_rate": 0.02, "max_depth": 3, "subsample": 0.8,
               "colsample_bytree": 0.8, "reg_lambda": 5.0, "n_jobs": 4, "random_state": random_state,
               "verbosity": 0, "eval_metric": "logloss", **params.get("xgboost", {})}
        )
    lgb = _optional("lightgbm")
    if lgb is not None:
        models["lightgbm"] = lgb.LGBMClassifier(
            **{"n_estimators": n_trees, "learning_rate": 0.02, "num_leaves": 8, "min_child_samples": 100,
               "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 5.0,
               "random_state": random_state, "verbose": -1, "n_jobs": 4, **params.get("lightgbm", {})}
        )
    return models


# Small grids searched with TimeSeriesSplit on the development period only.
PARAM_GRIDS = {
    "regression": {
        "ridge": [{"alpha": a} for a in (1.0, 10.0, 100.0, 1000.0)],
        "random_forest": [{"min_samples_leaf": m, "max_features": f} for m in (20, 50, 100) for f in (0.3, 0.6)],
        "xgboost": [{"max_depth": d, "learning_rate": lr} for d in (2, 3, 4) for lr in (0.01, 0.03)],
        "lightgbm": [{"num_leaves": n, "learning_rate": lr} for n in (4, 8, 16) for lr in (0.01, 0.03)],
    },
    "classification": {
        "logistic_regression": [{"C": c} for c in (0.01, 0.1, 1.0)],
        "random_forest": [{"min_samples_leaf": m, "max_features": f} for m in (20, 50, 100) for f in (0.3, 0.6)],
        "xgboost": [{"max_depth": d, "learning_rate": lr} for d in (2, 3, 4) for lr in (0.01, 0.03)],
        "lightgbm": [{"num_leaves": n, "learning_rate": lr} for n in (4, 8, 16) for lr in (0.01, 0.03)],
    },
}
