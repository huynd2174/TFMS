# Financial Market Analytics and Machine Learning for Stock Trend Forecasting

Leakage-free analysis and forecasting of five large US technology stocks (AAPL, AMZN, GOOG, MSFT, TSLA), January 2020 – February 2023. Rebuilt in December 2026 from a university project (TFMS, first uploaded to GitHub in November 2024).

## Executive summary

The original project reported a Random Forest with R² ≈ 0.9997 for stock prices. This rebuild shows that the number came from data leakage, then asks a more useful question: **what can actually be forecast from daily price and volume data?**

On a strict walk-forward test (Jan 2022 – Feb 2023, 1,395 predictions per model, hyperparameters chosen on earlier data only):

- **Next-day returns:** none of six models, including tuned XGBoost and LightGBM, beat the random-walk forecast (MAE 2.21–2.28% vs 2.19%).
- **Next-day direction:** classifiers reached 46–47% accuracy (ROC AUC < 0.5). They learned the 2020–21 bull-market base rate and kept predicting "up" in the 2022 bear market.
- **Next-day volatility:** a six-feature HAR-style regression explained 8.1% of the variance of absolute returns out of sample, against −3.6% for a constant forecast (Diebold–Mariano p = 0.001), and beat a per-ticker GARCH(1,1) benchmark (R² 0.037, DM p = 0.001).
- **Use of the signal:** a volatility-targeting rule cut the 2022 loss from −29.2% to −20.8% and the maximum drawdown from −46.4% to −30.4% compared with equal-weight buy-and-hold, after 10 bps costs. A block bootstrap confirms the lower drawdown (95% interval 7–26 points better) but not a better return (−42 to +24 points). Strategies timed by the return or direction models lost more than buy-and-hold.
- **Second market regime:** over January 2021 – February 2023 (a bull year and a bear year) volatility targeting again roughly halved the drawdown, but the classic rule sized by trailing 20-day volatility beat the rule sized by the HAR forecast (+11.7% vs +1.9%, bootstrap 95% interval for the gap −20.1 to −2.7 points): a statistically better forecast did not make a better trading rule.

The original Random Forest and LSTM are kept and re-run with their bugs fixed: neither beats the naive forecast (the LSTM was trained with three seeds and is statistically indistinguishable from copying yesterday's price). Everything runs in one notebook, offline, in about 6–7 minutes on a CPU.

## What the original project did, and what changed

The original project (first uploaded November 2024, kept unchanged in [`notebooks/legacy/`](notebooks/legacy/) apart from removing an API key) is the base of this rebuild. Every original component is still here, re-run with its bugs fixed, and the new work is added on top.

| Original notebook | What it did | Kept as-is | Fixed | Result after the fix |
|---|---|---|---|---|
| `RFR__.ipynb` | Random Forest + GridSearchCV (`n_estimators` 100/200/300 × `min_samples_leaf` 1/5/10) on Open, High, Low, Close, Volume, date → `Adj Close`; reported R² ≈ 0.9997 | Model, grid, inputs, target | Inputs were from the **same day** as the target and the split was random → previous-day inputs, chronological 80/20 split, `TimeSeriesSplit` CV; also tried the same model on returns | MAPE 2.72% (price target) and 2.21% (return target) vs 2.09% for "tomorrow = today" |
| `LSTM_.ipynb` | 2 × LSTM(50) + Dense, Adam, MSE, lookback 1, 100 epochs, on GOOG `Close`, 80/20 time split | Architecture, training settings, lookback, target, split | MinMaxScaler fitted on the **whole series** (test leak); first test day dropped; no baseline → scaler on training data only, run on all 5 tickers, compared with naive | MAPE 2.13% vs 2.09% naive; no ticker significantly different (3 seeds, DM test) |
| `correlation_analysis.ipynb` | Correlation between each method's single forecast and the actual close across 5 tickers (n = 5) | Comparing RFR, LSTM and actual prices by correlation | n = 5 → per ticker over 157 test days, on prices and on daily changes, next to naive | Price correlation 0.96–0.97 for every method **including naive**; change correlation LSTM 0.11, RF ≈ 0 |
| `SA_.ipynb` | NewsAPI MSFT headlines scored with TextBlob, labelled positive/neutral/negative | TextBlob scoring and the original labelling rule (`original_label`) | Hard-coded API key → `NEWSAPI_KEY` env var; point-in-time alignment of headlines to trading days | All original charts replayed when a key is set (env var or Kaggle secret); no historical dated news, so no sentiment result is claimed |

**Replayed step by step (notebook §13.0).** Before any summary, the notebook runs every step of the original notebooks again, in their original order, in two settings side by side: *original* (code as published, leaks included) and *fixed* (same steps, leaks removed). The original setting reproduces the published numbers, which shows the replay is faithful:

| Step | Original notebook printed | Original setting, re-run | Fixed setting |
|---|---|---|---|
| RFR, AAPL: best grid parameters | not printed in the notebook | `min_samples_leaf=1, n_estimators=300` | `min_samples_leaf=5, n_estimators=100` |
| RFR, AAPL: test R² / MAE | ≈ 0.9997 | 0.9997 / 0.33 USD | 0.9045 / 2.67 USD (naive: 0.9176 / 2.40 USD) |
| RFR, AAPL: CV R² per fold | ≈ 1.0 | 0.9995–0.9998 | −4.17 to 0.92 (`TimeSeriesSplit`) |
| RFR, AAPL: "tomorrow" forecast | 150.89 | 150.89 (for 2023-02-11, a Saturday) | 148.61 for 2023-02-13 |
| LSTM, GOOG: sequence shapes | (625, 1, 1) / (155, 1, 1) | identical | (626, 1, 1) / (157, 1, 1) |
| LSTM, GOOG: test MAE / R² | 1.95 / 0.928 | 2.07 / 0.924 (TensorFlow is not bit-for-bit reproducible) | 1.99 / 0.927 (naive: 1.95 / 0.928) |
| Correlation with actual close, n = 5 | RFR 0.999, LSTM 0.999, SA −0.344 | identical | the naive "last close" also scores 0.999, with a lower error |

The sentiment notebook's full chart set (bar, pie, average score, sorted headlines, summary table, histogram, box plot) runs when a NewsAPI key is provided as the `NEWSAPI_KEY` environment variable or a Kaggle secret.

**Added on top:** data quality checks, financial EDA with statistical tests, SQL analytics, a pooled 30-feature benchmark (Linear/Ridge/RF/XGBoost/LightGBM) with walk-forward evaluation, direction classification, volatility forecasting, a cost-aware backtest, tests and CI.

## Business problem

Charts in which a predicted price line sits right on top of the actual line are common, and usually misleading. A risk or portfolio team needs to know whether a model beats the naive "tomorrow = today" benchmark out of sample, whether a signal survives trading costs, and which quantities are forecastable at all. This project answers those questions with explicit baselines, significance tests and a cost-aware backtest.

## Key findings

| # | Finding | Evidence (all in `reports/metrics/`) |
|---|---|---|
| 0 | The original Random Forest and LSTM, with leaks fixed, do not beat "tomorrow = today" | MAPE RF 2.72%, RF on returns 2.21%, LSTM 2.13% vs naive 2.09% (mean of 5 tickers). RF significantly worse on 4 of 5 tickers (DM, 5%); LSTM worse on average for every seed but never significantly on any ticker, i.e. it copies yesterday — `original_models_fixed.csv`, `lstm_seed_robustness.csv` |
| 1 | The original R² ≈ 0.9997 was leakage: same-day `Close` was a feature for same-day `Adj Close` | With only past data, the Random Forest scored below "yesterday's close" on all five tickers (R² 0.65–0.93 vs 0.87–0.98) — `leakage_audit.csv` |
| 2 | Returns were not predictable | All models above the random-walk MAE; Linear Regression and Ridge significantly worse (DM p = 0.008, 0.044) — `return_regression.csv` |
| 3 | Direction was not predictable | Accuracy 46–47%, AUC 0.465–0.470; development period 55.5% up days, test 48.2% — `direction_classification.csv` |
| 4 | Volatility was predictable | R² 0.081 vs −0.036, RMSE 1.94% vs 2.06%; also beats GARCH(1,1) (R² 0.037, DM p = 0.001) — `volatility_forecast.csv` |
| 5 | Volatility targeting reduced bear-market losses | −20.8% vs −29.2% total return, −30.4% vs −46.4% max drawdown; Sharpe not improved (−1.03 vs −0.61) because returns were negative. Bootstrap: drawdown gain robust, return gain not — `backtest_summary.csv`, `backtest_bootstrap_vol_targeting_vs_buy_hold.csv` |
| 5b | A better volatility forecast did not make a better position-sizing rule | 2021 – Feb 2023: trailing-20-day-vol targeting +11.7% (Sharpe 0.39, max DD −26.5%), HAR-forecast targeting +1.9% (0.14, −30.4%), buy-and-hold +1.0% (0.18, −46.4%); HAR weights turn over 3× more — `vol_targeting_by_window.csv` |
| 6 | Big tech offers little internal diversification | Mean pairwise correlation 0.63, higher when volatility is high — notebook §10.3 |
| 7 | Returns have fat tails and volatility clusters | Excess kurtosis 2.6–6.1, Jarque–Bera p ≈ 0, Ljung–Box on squared returns p ≈ 0 for all tickers — `stationarity_autocorrelation.csv` |

## Dataset

Yahoo Finance daily OHLCV exports, 784 trading days per ticker (777 for TSLA), 2020-01-02 to 2023-02-10, shipped in `data/raw/` so the project runs offline. The window spans the COVID crash, the 2020–21 rally and the 2022 bear market. Data quality checks found no missing values, duplicates, invalid prices or OHLC inconsistencies (`reports/metrics/data_quality.csv`). Details: [`data/README.md`](data/README.md), [`docs/data_dictionary.md`](docs/data_dictionary.md).

## Technology stack

Python, pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, LightGBM, SQLite (window functions), Matplotlib, Seaborn, Jupyter, pytest, GitHub Actions.

## Project architecture

```mermaid
flowchart LR
    A[data/raw CSV<br/>5 tickers] --> B[Load and validate<br/>data.py]
    B --> C[Financial EDA<br/>analysis.py]
    B --> D[SQLite analytics<br/>sql/*.sql]
    B --> E[Features shifted t-1<br/>features.py]
    E --> F[Time-series CV tuning<br/>development period only]
    F --> G[Walk-forward by date<br/>refit every 21 days]
    G --> H[Metrics and tests<br/>DM, binomial]
    G --> I[Research backtest<br/>costs, vol targeting]
    C & D & H & I --> J[reports/figures<br/>reports/metrics]
```

## Methodology

1. **Data quality and cleaning:** missing values, duplicates, OHLC consistency, dividend adjustment check.
2. **Feature engineering:** 30 features (lagged returns, SMA/EMA ratios, RSI, MACD, Bollinger, ATR, momentum, volume z-score, market-wide features). Every feature is shifted one day; a unit test changes all prices from day *t* onward and asserts that no feature on day *t* changes.
3. **Three targets:** next-day return (regression), next-day direction (classification), next-day absolute return (volatility).
4. **Validation:** development period 2020-03-16 – 2021-12-31 for hyperparameter selection with expanding date-based folds; final test 2022-01-03 – 2023-02-10 with expanding walk-forward refits every 21 trading days. The test period is never used for selection.
5. **Baselines and tests:** random walk, historical mean, majority class, previous direction, constant volatility; Diebold–Mariano tests on per-date loss differentials; binomial tests on accuracy.
6. **Backtest:** long-only, 10 bps per trade, cost sensitivity 0–20 bps, compared with equal-weight buy-and-hold.

Full details: [`docs/methodology.md`](docs/methodology.md).

## Exploratory data analysis

| Growth of $1 | Risk vs return |
|---|---|
| ![Growth](reports/figures/01_growth_of_1usd.png) | ![Risk return](reports/figures/07_risk_return.png) |

| Fat tails and volatility clustering | Volatility and drawdowns |
|---|---|
| ![Distribution](reports/figures/02_return_distribution_and_acf.png) | ![Vol and drawdowns](reports/figures/03_volatility_and_drawdowns.png) |

## Visualization gallery

| Leakage audit | Original RF and LSTM, fixed |
|---|---|
| ![Leakage](reports/figures/13_leakage_audit.png) | ![Original models](reports/figures/13b_original_models_fixed.png) |

| Return models vs random walk | |
|---|---|
| ![Regression](reports/figures/14_return_regression.png) | |

| Direction classifiers | Volatility forecast |
|---|---|
| ![Classification](reports/figures/15_direction_classification.png) | ![Volatility](reports/figures/17_volatility_forecast.png) |

| Backtest | Monthly returns (SQL) |
|---|---|
| ![Backtest](reports/figures/19_backtest_equity_drawdown.png) | ![Monthly](reports/figures/12_monthly_returns_heatmap.png) |

| Volatility targeting in a bull and a bear year | |
|---|---|
| ![Two regimes](reports/figures/20_vol_targeting_two_regimes.png) | |

An interactive version of the main results is in [`reports/dashboard.html`](reports/dashboard.html) (download and open in a browser; plotly is loaded from its CDN). Other figures: correlation, volume vs move size, volatility regimes, technical indicators and permutation importance, all in [`reports/figures/`](reports/figures/).

## SQL analysis

Six reusable SQLite queries in [`sql/`](sql/), run inside the notebook and checked against pandas in the tests:

| File | Techniques |
|---|---|
| `01_daily_returns.sql` | `LAG` window |
| `02_monthly_performance.sql` | CTEs, `ROW_NUMBER` for month-end, month-over-month return, `RANK` across tickers |
| `03_moving_averages_drawdown.sql` | Moving `AVG` with `ROWS BETWEEN`, running `MAX`, drawdown |
| `04_yearly_summary.sql` | Yearly aggregates, year-over-year return with `LAG` |
| `05_volume_spikes.sql` | Trailing average excluding the current row, top-N per group |
| `06_running_total_and_streaks.sql` | Running `SUM`, gaps-and-islands for winning streaks |

## Model performance

**Original models, fixed** (chronological 80/20 split as in the original LSTM notebook; 29 June 2022 – 10 February 2023, 157 days per ticker, mean of 5 tickers)

| Model | Price MAPE % | Price correlation | Daily-change correlation | Direction acc. % |
|---|---|---|---|---|
| Naive: tomorrow = today | **2.091** | 0.969 | 0 (by construction) | 51.5* |
| LSTM, original architecture, scaler fixed | 2.133 | 0.970 | 0.109 | 48.4 |
| Random Forest, original grid, return target | 2.207 | 0.968 | −0.018 | 48.3 |
| Random Forest, original grid and target, leak fixed | 2.717 | 0.962 | 0.014 | 49.4 |

\*The naive forecast predicts no change, which counts as "down", so its hit rate equals the share of down days.

**Extension: pooled next-day return models** (walk-forward, Jan 2022 – Feb 2023, 1,395 predictions per model)

| Model | MAE % | RMSE % | R² | Direction acc. % | DM vs naive (p) |
|---|---|---|---|---|---|
| Naive zero return | **2.194** | **2.988** | −0.001 | 51.8 | – |
| Historical mean | 2.210 | 3.003 | −0.011 | 48.2 | 1.59 (0.11) |
| XGBoost | 2.222 | 3.028 | −0.028 | 48.5 | 1.48 (0.14) |
| Random Forest | 2.234 | 3.021 | −0.024 | 47.7 | 1.69 (0.09) |
| LightGBM | 2.240 | 3.030 | −0.030 | 47.2 | 1.78 (0.08) |
| Ridge | 2.244 | 3.027 | −0.028 | 48.1 | 2.02 (0.04) |
| Linear Regression | 2.281 | 3.080 | −0.064 | 50.9 | 2.66 (0.008) |

**Next-day direction**

| Model | Accuracy % | F1 up % | F1 macro % | ROC AUC | Predicted up % |
|---|---|---|---|---|---|
| Majority class | 48.2 | 65.0 | 32.5 | 0.478 | 100.0 |
| Previous direction | 52.3 | 50.5 | 52.3 | 0.523 | 48.1 |
| Logistic Regression | 46.9 | 59.0 | 41.8 | 0.470 | 81.5 |
| Random Forest | 46.3 | 57.9 | 41.9 | 0.469 | 79.4 |
| XGBoost | 47.0 | 61.2 | 38.9 | 0.465 | 88.2 |
| LightGBM | 45.9 | 58.2 | 40.9 | 0.465 | 81.1 |

"Previous direction" has a one-sided binomial p = 0.043 against 50%, which does not survive a correction for the six models compared.

**Next-day volatility (absolute return)**

| Model | MAE % | RMSE % | R² | DM vs constant (p) |
|---|---|---|---|---|
| Training mean (constant) | 1.429 | 2.064 | −0.036 | – |
| Rolling 20-day volatility | 1.457 | 1.985 | 0.042 | −2.54 (0.012) |
| **HAR-style linear (6 features)** | **1.425** | **1.944** | **0.081** | −3.32 (0.001) |
| LightGBM (30 features) | 1.434 | 1.945 | 0.080 | −3.51 (0.0005) |
| GARCH(1,1) per ticker | 1.488 | 1.990 | 0.037 | −2.05 (0.041) |

HAR-style linear vs GARCH(1,1): DM −3.24 (p = 0.001).

**Backtest, Jan 2022 – Feb 2023, 10 bps per trade**

| Strategy | Total return % | Ann. vol % | Max drawdown % | Sharpe | Avg. exposure % |
|---|---|---|---|---|---|
| Equal-weight buy-and-hold | −29.2 | 38.8 | −46.4 | −0.61 | 100 |
| Long/flat on LightGBM return forecast | −39.2 | 34.4 | −50.3 | −1.14 | 82.5 |
| Long/flat on LightGBM direction | −45.6 | 34.2 | −55.0 | −1.43 | 81.1 |
| Volatility targeting (20%) | −20.8 | 18.7 | −30.4 | −1.03 | 51.9 |

Volatility targeting minus buy-and-hold, circular block bootstrap (10-day blocks, 2,000 resamples), 95% intervals: total return +8.4 points (−41.6 to +23.8), volatility −20.1 (−22.7 to −17.4), max drawdown +16.0 (+7.3 to +25.6).

## Recommendations

- Benchmark every price forecast against the random walk with a significance test; treat price-level R² as meaningless.
- Use daily price-based models for **risk** (position sizing, limits, hedging budgets), not for directional bets.
- For position sizing, start from the simple trailing-volatility rule; it held up in both a bull and a bear year, while the more accurate HAR forecast did worse once turned into trades. Test any forecast-driven rule against that simple rule, not only against buy-and-hold.
- Retrain on a schedule and monitor base rates: a classifier predicting "up" on 80% of days when half the days are down is an early warning.
- Diversify outside one sector; correlations rose in the sell-offs.

## Repository structure

```
TFMS/
├── README.md, CHANGELOG.md, requirements.txt, pyproject.toml
├── data/raw/                     5 Yahoo Finance CSV files
├── notebooks/
│   ├── 00_complete_analysis.ipynb   main notebook (Kaggle-ready, executed)
│   └── legacy/                      original notebooks, unchanged except the API key
├── src/tfms/                     data, features, models, backtest, metrics, strategy,
│                                 analysis, sql, sentiment, pipeline, visualization,
│                                 original (original RF/LSTM pipeline, fixed)
├── sql/                          6 SQLite queries
├── scripts/
│   ├── build_notebook.py         builds the notebook from src + narrative
│   ├── notebook_cells.py         notebook narrative and analysis cells
│   ├── run_backtest.py           per-ticker price-forecast backtest (earlier stage)
│   └── leakage_demo.py           reproduces the original R²
├── tests/                        43 pytest tests
├── reports/
│   ├── figures/  metrics/        outputs of the notebook
│   ├── executive_summary.md
│   └── audit_before_after.md
├── docs/                         methodology, data dictionary, Kaggle guide,
│                                 interview guide (Vietnamese), CV entries
└── .github/workflows/ci.yml
```

## How to run on Kaggle

**Tested on Kaggle** (private notebook, CPU, no internet, 18 Dec 2026): Run All finished in 910 s (Version 6, all sections including the step-by-step replay of the original notebooks, the two-regime backtest and the dashboard; the Random Forest replay and correlations match the local run exactly, the LSTM within TensorFlow's run-to-run variation) with only the CSV dataset attached. Steps in [`docs/kaggle_guide.md`](docs/kaggle_guide.md): upload `data/raw/*.csv` as a dataset, import the notebook, attach the dataset, Run All (CPU, no internet, no API key).

## How to run locally

```bash
git clone https://github.com/huynd2174/TFMS.git && cd TFMS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 43 tests
jupyter notebook notebooks/00_complete_analysis.ipynb   # Run All, ~6–7 min locally, ~14 min on a Kaggle CPU (the LSTM with 3 seeds takes most of it)
TFMS_FAST=1 jupyter nbconvert --to notebook --execute notebooks/00_complete_analysis.ipynb  # quick check
```

After editing anything in `src/tfms/` or `scripts/notebook_cells.py`, run `python scripts/build_notebook.py` (a test fails if the notebook is out of date).

**Test status:** tested locally with the full dataset (Python 3.13; pandas 3.1.2 / scikit-learn 1.10, and again with pandas 2.2.3 / scikit-learn 1.5.2, same results except Linear Regression MAE 2.275% vs 2.281%). Tested on Kaggle (Python 3.13.18, pandas 2.3.3, CPU): all metrics match the local run except the LSTM, because TensorFlow training is not bit-for-bit reproducible across machines: mean MAPE 2.12–2.18% across seeds on Kaggle vs 2.13% locally, still above naive on average and never significantly different from it on any ticker.

## Limitations

- Five surviving mega-cap tech stocks and about three years of data: selection and survivorship bias; results do not generalise to all equities.
- One out-of-sample window (a bear market); another window could change the backtest ranking.
- Daily close-to-close data only; absolute return is a noisy volatility proxy.
- No dated historical news data, so the sentiment hypothesis of the original project is not tested (the point-in-time alignment code is implemented and unit-tested).
- Simplified backtest: flat costs, no slippage model, no taxes, daily rebalancing, risk-free rate 0. Research only, not investment advice.

## Future improvements

- Longer history and a broader universe including delisted stocks.
- Dated financial news with VADER/FinBERT using the existing point-in-time alignment.
- Realised-volatility (intraday) benchmarks for the volatility model.
- Purged and embargoed cross-validation for multi-day horizons.
- Several out-of-sample windows for the volatility-targeting rule.

## References

Diebold & Mariano (1995); Harvey, Leybourne & Newbold (1997); Corsi (2009), HAR model; Moreira & Muir (2017), volatility-managed portfolios; Cont (2001), stylised facts of returns; Wilder (1978), RSI and ATR; Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*.

## Author

Duc Huy Nguyen ([@huynd2174](https://github.com/huynd2174)), VNU University of Engineering and Technology. Original project uploaded November 2024; analysis rebuilt December 2026. The legacy notebooks in `notebooks/legacy/` are the original coursework.
