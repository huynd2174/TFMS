"""Forecasters for the next-day return. Every model has fit(X, y) and predict(X)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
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


def make_models(random_state: int = 42) -> dict:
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
