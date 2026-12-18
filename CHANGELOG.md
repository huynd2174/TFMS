# Changelog

## 1.3.0 (December 2026): the original notebooks replayed step by step

### Added
- **Notebook §13.0:** every step of `RFR__.ipynb` (AAPL), `LSTM_.ipynb` (GOOG) and `correlation_analysis.ipynb` is run again in its original order, with every table, printed metric and chart, in two settings side by side: *original* (as published, leaks included) and *fixed* (same steps, leaks removed). The original setting reproduces the published numbers (RF next-day forecast 150.89, LSTM shapes (625, 1, 1)/(155, 1, 1), correlations 0.999/0.999/−0.344).
- `rf_step_by_step`, `lstm_step_by_step`, `original_prepare_stock_data` (the original function, unchanged), `original_correlations`, `sentiment_summary`, `ORIGINAL_REPORTED` in `src/tfms/original.py`.
- Full `SA_.ipynb` chart set in §14.1 (bar, pie, average score, sorted headlines, summary statistics, histogram, box plot); the key is read from `NEWSAPI_KEY` or a Kaggle secret (`get_newsapi_key`), and `requests` is used if `newsapi-python` is missing.
- Tested on Kaggle (private, CPU): Run All in 910 s (Version 6); RF replay, correlations and the published-number checks identical to the local run, LSTM GOOG within TensorFlow's run-to-run variation (original-setting test MAE 2.02 vs 2.07 locally and 1.95 published).
- 13 tests (6 for the replays, 7 hand-computed strategy and indicator tests): 56 in total.

### Found while replaying
- The original Random Forest's "tomorrow" forecast was dated 2023-02-11, a Saturday (date + 1 day).
- The original LSTM's "next-day" forecast used the 2023-02-08 price as input (the sequence builder dropped the last days), so it forecast 2023-02-09, not the day after the data.
- With n = 5, a forecast equal to each stock's last close also correlates 0.999 with the actual close and has a lower mean error than either model.

## 1.2.0 (December 2026): second market regime and interactive dashboard

### Added
- **Volatility targeting in a second regime** (`run_vol_targeting_windows`, notebook §14.2): the HAR model is re-run walk-forward from January 2021 so the rules are judged in the 2021 bull market as well as the 2022 bear market.
- **Model-free benchmark rule** (`rolling_vol_weights`): position size from trailing 20-day volatility. It beat the HAR-forecast rule in both windows (+11.7% vs +1.9% over 2021 – Feb 2023; bootstrap 95% interval for the gap −20.1 to −2.7 points), even with zero costs.
- **Interactive dashboard** (`src/tfms/dashboard.py`, `reports/dashboard.html`, notebook §14.3), built from the saved metric files; optional plotly dependency.
- 3 tests (rolling weights, walk-forward windows, dashboard): 43 in total.

## 1.1.0 (December 2026): self-review fixes

### Added
- **LSTM seed robustness:** the original LSTM is trained with three seeds (`lstm_seed_robustness.csv`); averaged over tickers every seed is above naive on both machines tested; per ticker the ranking depends on the machine (TensorFlow is not bit-for-bit reproducible).
- **Diebold–Mariano tests for the original models** against the naive forecast, per ticker (`dm_p_vs_naive` in `original_models_fixed.csv`). The Random Forest is significantly worse on 4 of 5 tickers; the LSTM is never significantly different from naive (local and Kaggle runs).
- **GARCH(1,1) volatility benchmark** (`src/tfms/garch.py`, numpy/scipy only, per-ticker MLE on expanding windows). It beats the constant forecast (R² 0.037) but loses to the HAR-style model (DM p = 0.001).
- **Block bootstrap of the backtest** (`block_bootstrap_difference`): the drawdown reduction of volatility targeting is robust, the return gain is not.
- 3 tests (GARCH parameter recovery and no look-ahead, bootstrap, notebook checks): 40 in total.

## 1.0.0 (December 2026): rebuild as a financial analytics and forecasting project

Original university project (first uploaded to GitHub on 2024-11-15): four notebooks (LSTM, Random Forest, NewsAPI sentiment, correlation) and five CSV files.

### Fixed
- **Data leakage in the Random Forest notebook.** It predicted `Adj Close` from the same day's `Close` with a random split (reported R² ≈ 0.9997). Reproduced and explained in §13.1 of the notebook.
- **Scaler fitted on the full series** in the LSTM notebook (test data leaked into the MinMaxScaler); the first test day was also dropped by the sequence builder. Fixed in `original.py` with the original architecture unchanged.
- **Hard-coded NewsAPI key** removed from `SA_.ipynb` (now read from `NEWSAPI_KEY`). The key remains in older commits and must be revoked.
- **Absolute Windows path** (`C:/Users/DELL/...`) replaced by automatic data discovery.
- **Correlation analysis on five points** replaced by statistically tested evaluation on 1,395 out-of-sample predictions.

### Added
- `notebooks/00_complete_analysis.ipynb`: one Kaggle-ready notebook (Run All, CPU, ~6–7 min, `TFMS_FAST=1` smoke mode).
- `src/tfms/`: data loading and quality checks, 30 leakage-free features (technical indicators and market features), walk-forward evaluation by date, time-series CV tuning, baselines, Diebold–Mariano and binomial tests, volatility forecasting, research backtest with costs, financial statistics, point-in-time news alignment.
- `sql/`: six SQLite queries (CTEs, window functions, gaps-and-islands), verified against pandas in tests.
- `src/tfms/original.py`: the original Random Forest (same grid and inputs), LSTM (same architecture and training settings), correlation analysis and TextBlob labelling, re-run with the leaks fixed and compared with the naive forecast on all 5 tickers.
- 37 unit tests, notebook consistency check, GitHub Actions CI.
- English README and docs, Vietnamese interview guide, before/after audit.

### Changed
- Data moved to `data/raw/`, original notebooks kept unchanged (except the key) in `notebooks/legacy/`.

## 0.1.0 (2024-11-15, first upload)
- Original university project.
