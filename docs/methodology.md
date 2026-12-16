# Methodology

## 1. Questions
1. What did return, risk, drawdown and correlation look like for five large tech stocks in 2020–2023?
2. Can next-day **returns** or **direction** be forecast from price, volume and technical indicators better than a naive baseline?
3. Can next-day **volatility** be forecast?
4. Do the forecasts help a simple long-only strategy after costs?

## 2. Leakage controls
| Risk | Control | Verified by |
|---|---|---|
| Features use the target day | All raw indicators shifted by one day | `test_features_do_not_see_the_future`, `test_panel_features_do_not_see_the_future` (prices from day t onward are multiplied; no feature at t changes) |
| Random split of time series | Chronological split; walk-forward by date | `test_walk_forward_panel_trains_only_on_the_past` (`train_end < Date` for every prediction) |
| Preprocessing fitted on test data | Scalers inside scikit-learn pipelines, refitted in each walk-forward step | Pipeline design |
| Hyperparameters tuned on test data | Grid search with 4 expanding date-based folds inside 2020-03-16 … 2021-12-31 only | `time_series_cv_score` receives the development frame only |
| News used before it was public | `align_news_to_trading_days` maps a headline to the first return it may forecast, using the 16:00 New York close | `test_news_alignment_respects_market_close` |

## 3. Evaluation design
- **Development period:** 2020-03-16 to 2021-12-31 (first ~50 trading days are indicator warm-up).
- **Test period:** 2022-01-03 to 2023-02-10, 279 trading days × 5 tickers = 1,395 predictions per model.
- **Walk-forward:** expanding window, refit every 21 trading days on all rows dated before the block.
- **Pooled model:** one model for all five tickers (more training data); splits are by date so all tickers of a day are on the same side.
- **Baselines:** zero return (random walk), historical mean, majority class, previous-day direction, training-mean absolute return, scaled 20-day volatility.
- **Metrics:** regression MAE, RMSE, R², directional accuracy; classification accuracy, precision, recall, F1 (up class and macro), ROC AUC, Brier; volatility MAE, RMSE, R², correlation.
- **Significance:** Diebold–Mariano test on the per-date average squared-error differential (averaging across tickers first avoids treating correlated same-day errors as independent), with the Harvey et al. small-sample correction; one-sided binomial tests for accuracy vs 50% and vs the training majority rate.

## 4. Models
| Task | Models |
|---|---|
| Return regression | Naive zero, historical mean, Linear Regression, Ridge, Random Forest, XGBoost, LightGBM |
| Direction classification | Majority class, previous direction, Logistic Regression, Random Forest, XGBoost, LightGBM |
| Volatility regression | Training mean, scaled 20-day rolling std, HAR-style linear regression (6 features), LightGBM (30 features) |

**Original models (base of the project).** The original Random Forest (GridSearchCV over n_estimators 100/200/300 × min_samples_leaf 1/5/10 on OHLCV inputs, target Adj Close) and the original LSTM (2 × LSTM(50) + Dense, Adam, MSE, lookback 1, 100 epochs, batch 32, target Close) are re-run per ticker on the original chronological 80/20 split (test 29 June 2022 – 10 February 2023). Fixes only: previous-day inputs and TimeSeriesSplit CV for the forest; scaler fitted on training data only for the LSTM; a naive baseline for both; correlation analysis over the whole test period instead of n = 5. The pooled benchmark below extends this design; it does not include the LSTM because ~450 development days per ticker leave a recurrent network no advantage over the per-ticker LSTM result already reported.

## 5. Backtest
Long-only, equal 1/N sleeve per ticker, daily rebalanced, close-to-close, 10 bps cost per unit of position change, risk-free rate 0. Strategies: buy-and-hold; long/flat on LightGBM return forecast > 0; long/flat on LightGBM P(up) > 0.5; volatility targeting with weight = min(1, 20% / forecast annual vol). Thresholds fixed in advance. Cost sensitivity at 0, 5, 10, 20 bps.

## 6. Reproducibility
Seeds fixed (42); deterministic results verified by running the notebook twice and on a second library stack (pandas 2.2.3, scikit-learn 1.5.2): all metrics identical except plain Linear Regression, whose MAE differed in the third decimal (2.275% vs 2.281%).
