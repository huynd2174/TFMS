# Changelog

## 1.0.0 (December 2026): rebuild as a financial analytics and forecasting project

Original university project (first uploaded to GitHub on 2024-11-15): four notebooks (LSTM, Random Forest, NewsAPI sentiment, correlation) and five CSV files.

### Fixed
- **Data leakage in the Random Forest notebook.** It predicted `Adj Close` from the same day's `Close` with a random split (reported R² ≈ 0.9997). Reproduced and explained in §13.1 of the notebook.
- **Scaler fitted on the full series** in the LSTM notebook (test data leaked into the MinMaxScaler).
- **Hard-coded NewsAPI key** removed from `SA_.ipynb` (now read from `NEWSAPI_KEY`). The key remains in older commits and must be revoked.
- **Absolute Windows path** (`C:/Users/DELL/...`) replaced by automatic data discovery.
- **Correlation analysis on five points** replaced by statistically tested evaluation on 1,395 out-of-sample predictions.

### Added
- `notebooks/00_complete_analysis.ipynb`: one Kaggle-ready notebook (Run All, CPU, ~80 s, `TFMS_FAST=1` smoke mode).
- `src/tfms/`: data loading and quality checks, 30 leakage-free features (technical indicators and market features), walk-forward evaluation by date, time-series CV tuning, baselines, Diebold–Mariano and binomial tests, volatility forecasting, research backtest with costs, financial statistics, point-in-time news alignment.
- `sql/`: six SQLite queries (CTEs, window functions, gaps-and-islands), verified against pandas in tests.
- 31 unit tests, notebook consistency check, GitHub Actions CI.
- English README and docs, Vietnamese interview guide, before/after audit.

### Changed
- Data moved to `data/raw/`, original notebooks kept unchanged (except the key) in `notebooks/legacy/`.

## 0.1.0 (2024-11-15, first upload)
- Original university project.
